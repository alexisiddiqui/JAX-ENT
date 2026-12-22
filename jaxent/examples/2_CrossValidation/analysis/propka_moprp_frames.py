#!/usr/bin/env python3
"""PROPKA pKa of every titratable group in every frame of the MoPrP ensembles  (2026-11-22).

Input for the His64 (mouse His186) offset of peptides 60-74 / 68-75 (docs/moprp_bv_prior_20261116 section 14).
Frames: the archived 101-construct cluster ensembles (the ones featurised in fitting/jaxENT/_featurise_a101_k109),
data/_archived_MoPrP101/_cluster_MoPrP{,_filtered}/clusters/all_clusters.xtc on data/MoPrP_max_plddt_4334.pdb
(resid == sequence position; mouse = resid + 122), 500 frames each, in feature / frame-weight order.  Each frame is
written as a heavy-atom PDB and run through PROPKA 3 (``propka3``; not in the project venv, pass --propka).

Writes to --out:
  pka_frames.csv        ensemble, frame, group, resid, chain, pKa, model_pKa (PROPKA SUMMARY section)
  stability_frames.csv  ensemble, frame, pH, dG_fold (PROPKA "free energy of folding vs pH", kcal/mol, neutral
                        reference; whole protein, all titratable groups)
  pka/<ensemble>/f<frame>.pka  the raw PROPKA outputs
  run.json              inputs, PROPKA version, timing

  python jaxent/examples/2_CrossValidation/analysis/propka_moprp_frames.py --propka /home/alexi/anaconda3/bin/propka3
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"data"
TOPOLOGY = DATA/"MoPrP_max_plddt_4334.pdb"
TRAJECTORIES = {"AF2_MSAss": DATA/"_archived_MoPrP101"/"_cluster_MoPrP"/"clusters"/"all_clusters.xtc",
                "AF2_filtered": DATA/"_archived_MoPrP101"/"_cluster_MoPrP_filtered"/"clusters"/"all_clusters.xtc"}


def parse_pka(text):
    """(summary rows, stability rows) from a PROPKA .pka file."""
    lines = text.splitlines()
    summ, stab = [], []
    i = next(k for k, l in enumerate(lines) if l.startswith("SUMMARY OF THIS PREDICTION"))
    for l in lines[i+2:]:
        if l.startswith("---"):
            break
        f = l.split()
        if len(f) >= 5:
            summ.append(dict(group=f[0], resid=int(f[1]), chain=f[2], pKa=float(f[3]), model_pKa=float(f[4])))
    i = next(k for k, l in enumerate(lines) if l.startswith("Free energy of"))
    for l in lines[i+1:]:
        f = l.split()
        if len(f) != 2:
            break
        stab.append(dict(pH=float(f[0]), dG_fold=float(f[1])))
    return summ, stab


def run_frame(propka, pdb_text, pka_path):
    with tempfile.TemporaryDirectory() as tmp:
        pdb = Path(tmp)/"frame.pdb"
        pdb.write_text(pdb_text)
        subprocess.run([propka, "-q", pdb.name], cwd=tmp, check=True, capture_output=True)
        text = (Path(tmp)/"frame.pka").read_text()
    pka_path.write_text(text)
    return parse_pka(text)


def frames_as_pdb(traj):
    import MDAnalysis as mda
    warnings.filterwarnings("ignore")
    u = mda.Universe(str(TOPOLOGY), str(traj))
    with tempfile.TemporaryDirectory() as tmp:
        for ts in u.trajectory:
            p = Path(tmp)/"f.pdb"
            u.atoms.write(str(p))
            yield ts.frame, p.read_text()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--propka", default="propka3", help="PROPKA 3 executable")
    ap.add_argument("--out", type=Path, default=HERE/"_moprp_propka_20261122")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    version = subprocess.run([args.propka, "--version"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    summ, stab = [], []
    for ens, traj in TRAJECTORIES.items():
        (args.out/"pka"/ens).mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            futs = {pool.submit(run_frame, args.propka, text, args.out/"pka"/ens/f"f{fr:04d}.pka"): fr
                    for fr, text in frames_as_pdb(traj)}
            for fut in concurrent.futures.as_completed(futs):
                fr = futs[fut]
                s, g = fut.result()
                summ += [dict(ensemble=ens, frame=fr, **r) for r in s]
                stab += [dict(ensemble=ens, frame=fr, **r) for r in g]
        print(f"[{ens}] {len(futs)} frames", flush=True)
    pd.DataFrame(summ).sort_values(["ensemble", "frame", "group", "resid"]).to_csv(args.out/"pka_frames.csv", index=False)
    pd.DataFrame(stab).sort_values(["ensemble", "frame", "pH"]).to_csv(args.out/"stability_frames.csv", index=False)
    (args.out/"run.json").write_text(json.dumps(dict(
        utc=datetime.now(timezone.utc).isoformat(), propka=args.propka, propka_version=version,
        topology=str(TOPOLOGY), trajectories={k: str(v) for k, v in TRAJECTORIES.items()},
        wall_s=time.time()-t0), indent=2))
    d = pd.DataFrame(summ)
    his = d[(d.group == "HIS")].groupby(["ensemble", "resid"]).pKa.describe()[["mean", "std", "min", "max"]]
    print(his.round(2).to_string())


if __name__ == "__main__":
    main()
