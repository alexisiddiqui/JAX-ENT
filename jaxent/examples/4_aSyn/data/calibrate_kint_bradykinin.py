"""Per-buffer intrinsic-rate correction for aSyn from the bradykinin control (Seetaloo et al. 2022, SI Fig. S5).

Bradykinin (RPPGFSPFR, unstructured, 5 exchangeable amides: G4 F5 S6 F8 R9) was labelled in every buffer.
HDXrate (via jaxent's calculate_HDXrate_from_sequence: 293 K, pD = measured pH with no +0.4, s^-1) predicts
its residue rates k_i at that pD but knows nothing about ionic strength, Ca/Mg or citrate.  One factor c per
buffer is fitted so that  D(t) = (N/n) sum_i (1 - exp(-c k_i t)),  N = 5 (MaxUptake),  matches the measured
curve ("Figure S5-right panel", labelling time in ms).  Corrected intrinsic rates are then c * k_HDXrate.

Lysosomal: bradykinin is ~96 % exchanged at the first time point (10 s), so c is not identifiable there.
User decision 2026-11-12: use the Tris factor for Lysosomal (marked "assumed" in the output).

Output: data/_aSyn/kint_bradykinin_correction.json and kint_bradykinin_fit.png

  python jaxent/examples/4_aSyn/data/calibrate_kint_bradykinin.py
"""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from jaxent.src.models.func.uptake import calculate_HDXrate_from_sequence

HERE = Path(__file__).resolve().parent
DATA = HERE / "_aSyn"
XLSX = DATA / "ac2c03183_si_002.xlsx"
SHEET = "Figure S5-right panel"
SEQUENCE = "RPPGFSPFR"
N_EXCHANGEABLE = 5.0
TEMPERATURE_K = 293.0
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
ASSUMED = {"Lysosomal": ("Tris_only", "bradykinin is ~96 % exchanged at the first time point (10 s); "
                                      "c not identifiable, Tris factor used (user decision 2026-11-12)")}
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def read_sheet(path: Path, name: str) -> list[list[str]]:
    """One worksheet of an xlsx as rows of strings (stdlib only; openpyxl is not installed)."""
    z = zipfile.ZipFile(path)
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.attrib["Id"]: r.attrib["Target"] for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    sheet = next(s for s in wb.find("m:sheets", NS) if s.attrib["name"] == name)
    target = rels[sheet.attrib["{%s}id" % NS["r"]]]
    target = target if target.startswith("xl/") else "xl/" + target

    def col(ref):
        n = 0
        for ch in "".join(c for c in ref if c.isalpha()):
            n = n * 26 + ord(ch) - 64
        return n - 1

    table = []
    for row in ET.fromstring(z.read(target)).find("m:sheetData", NS):
        vals = {}
        for c in row:
            v = c.find("m:v", NS)
            if v is not None:
                vals[col(c.attrib["r"])] = shared[int(v.text)] if c.attrib.get("t") == "s" else v.text
        table.append([vals.get(i, "") for i in range(max(vals) + 1)] if vals else [])
    return table


def load_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rows = read_sheet(XLSX, SHEET)
    header = [h.strip().replace(" ", "_") for h in rows[0]]
    curves = {}
    for j, cond in enumerate(CONDITIONS):
        col = header.index(cond)
        if "ms" not in rows[1][col]:
            raise ValueError(f"unexpected time unit in {SHEET}: {rows[1][col]!r}")
        t = np.array([float(r[col]) for r in rows[2:] if len(r) > col and r[col] != ""]) / 1000.0
        d = np.array([float(r[col + 1]) for r in rows[2:] if len(r) > col and r[col] != ""])
        curves[cond] = (t, d)
    return curves


def ph_table() -> dict[str, float]:
    ph = pd.read_csv(DATA / "aSyn_pH.csv", skiprows=1)
    return {c.strip().replace(" ", "_"): float(ph[c].iloc[0]) for c in ph.columns}


def fit(t, d, k):
    def resid(x):
        return N_EXCHANGEABLE / len(k) * (1 - np.exp(-np.exp(x[0]) * k[None, :] * t[:, None])).sum(1) - d
    r = least_squares(resid, [0.0])
    return float(r.x[0]), float(np.sqrt(np.mean(r.fun ** 2)))


def main():
    curves, ph = load_curves(), ph_table()
    out = {"source": f"{XLSX.name} sheet '{SHEET}'", "sequence": SEQUENCE, "n_exchangeable": N_EXCHANGEABLE,
           "temperature_K": TEMPERATURE_K, "kint": "calculate_HDXrate_from_sequence, pD = measured pH, s^-1",
           "model": "D(t) = N/n * sum_i (1 - exp(-c k_i t)), one c per buffer", "conditions": {}}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for j, cond in enumerate(CONDITIONS):
        t, d = curves[cond]
        k = np.asarray(calculate_HDXrate_from_sequence(SEQUENCE, TEMPERATURE_K, ph[cond]), float)
        k = k[np.isfinite(k) & (k > 0)]
        if len(k) != int(N_EXCHANGEABLE):
            raise ValueError(f"{cond}: expected {N_EXCHANGEABLE:g} exchangeable amides, got {len(k)}")
        lnc, rmse = fit(t, d, k)
        out["conditions"][cond] = dict(pD=ph[cond], ln_c_fit=lnc, c_fit=float(np.exp(lnc)), rmse_Da=rmse,
                                       k_hdxrate_s=[float(v) for v in k], first_point_fraction=float(d[1] / N_EXCHANGEABLE))
        tt = np.geomspace(max(t[1] / 10, 1e-3), t[-1], 200)
        line, = ax.plot(t[1:], d[1:], "o", label=f"{cond} (c={np.exp(lnc):.3g}, rmse {rmse:.2f} Da)")
        ax.plot(tt, N_EXCHANGEABLE / len(k) * (1 - np.exp(-np.exp(lnc) * k[None, :] * tt[:, None])).sum(1),
                "-", color=line.get_color())
        ax.plot(tt, N_EXCHANGEABLE / len(k) * (1 - np.exp(-k[None, :] * tt[:, None])).sum(1),
                ":", color=line.get_color(), lw=0.9)
    for cond, (src, why) in ASSUMED.items():
        e = out["conditions"][cond]
        e.update(ln_c=out["conditions"][src]["ln_c_fit"], c=out["conditions"][src]["c_fit"], assumed=why)
    for cond, e in out["conditions"].items():
        e.setdefault("ln_c", e["ln_c_fit"]); e.setdefault("c", e["c_fit"])
    ax.set_xscale("log"); ax.set_xlabel("labelling time (s)"); ax.set_ylabel("bradykinin uptake (Da)")
    ax.set_title("Bradykinin: measured (o), fitted c·k_HDXrate (—), HDXrate alone (···)", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(DATA / "kint_bradykinin_fit.png", dpi=160)
    (DATA / "kint_bradykinin_correction.json").write_text(json.dumps(out, indent=2))
    for cond, e in out["conditions"].items():
        print(f"{cond:14s} pD {e['pD']}  fitted c {e['c_fit']:8.3f} (ln {e['ln_c_fit']:.3f}, rmse {e['rmse_Da']:.3f} Da)"
              f"  used c {e['c']:.3f}{'  [assumed]' if 'assumed' in e else ''}")


if __name__ == "__main__":
    main()
