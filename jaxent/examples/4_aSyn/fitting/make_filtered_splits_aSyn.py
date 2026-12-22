"""Derive a residue-filtered split type from existing aSyn residue-PF splits, plus a measured-sigma precision.

For every condition, copies <_datasplits>/<cond>/<source>/split_k/{train,val}_{topology.json,dfrac.csv} into
<_datasplits>/<cond>/<name>/split_k/ with the excluded residues removed (all other residues keep their split
membership, so results stay comparable with <source>), and writes
<_datasplits>/<cond>/<name>/precision_measured.npz : diagonal precision 1/sigma^2 indexed by fragment_index
(the loader slices it with each datapoint's fragment_index), sigma = SD/k_obs from data/_aSyn/aSyn_PF_sigma.csv
(measured, the SI "Standard deviation Error" of the reported rate), floored at the condition median where the
SI SD is 0.  User decisions 2026-11-12: drop the N-tip residues 2-9; measured sigma only.

  python jaxent/examples/4_aSyn/fitting/make_filtered_splits_aSyn.py --exclude 2-9 --name sequence_cluster_noNtip
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import jaxent.src.interfaces.topology as pt

HERE = Path(__file__).resolve().parent
SPLITS = HERE / "_datasplits"
DATA = HERE.parent / "data" / "_aSyn"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")


def parse_ranges(text):
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="sequence_cluster")
    ap.add_argument("--exclude", required=True, help="residue ranges, e.g. 2-9 or 2-4,55")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    excl = parse_ranges(args.exclude)
    sigma = pd.read_csv(DATA / "aSyn_PF_sigma.csv", index_col=0)
    for cond in CONDITIONS:
        src, dst = SPLITS / cond / args.source, SPLITS / cond / args.name
        for split in sorted(p.name for p in src.glob("split_*")):
            (dst / split).mkdir(parents=True, exist_ok=True)
            for part in ("train", "val"):
                top = pt.PTSerialiser.load_list_from_json(src / split / f"{part}_topology.json")
                df = pd.read_csv(src / split / f"{part}_dfrac.csv")
                keep = [i for i, t in enumerate(top) if int(t.residues[0]) not in excl]
                pt.PTSerialiser.save_list_to_json([top[i] for i in keep], dst / split / f"{part}_topology.json")
                df.iloc[keep].to_csv(dst / split / f"{part}_dfrac.csv", index=False)
        full = pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")
        s = sigma[cond]
        floor = float(np.median(s[s > 0]))
        n = max(int(t.fragment_index) for t in full) + 1
        prec = np.eye(n)
        rows = []
        for t in full:
            r = int(t.residues[0])
            sg = max(float(s.loc[r]), floor)
            prec[t.fragment_index, t.fragment_index] = 1.0 / sg ** 2
            rows.append(dict(residue=r, fragment_index=int(t.fragment_index), sigma_measured=float(s.loc[r]),
                             sigma_used=sg, excluded=r in excl))
        np.savez(dst / "precision_measured.npz", precision=prec)
        pd.DataFrame(rows).to_csv(dst / "precision_measured_sigma.csv", index=False)
        (dst / "filter_info.json").write_text(json.dumps(dict(source=args.source, excluded_residues=sorted(excl),
                                                              sigma="SD/k_obs (measured), floored at condition median",
                                                              sigma_floor=floor), indent=2))
        ntr = sum(len(pt.PTSerialiser.load_list_from_json(dst / sp / "train_topology.json")) for sp in ("split_000", "split_001", "split_002"))
        print(f"{cond}: {dst}  floor sigma {floor:.3f}  train residues over 3 splits {ntr}")


if __name__ == "__main__":
    main()
