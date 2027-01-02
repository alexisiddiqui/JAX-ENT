"""Segment-grouped, sequence-cluster-stratified train/val splits for the aSyn residue-PF fits (one split shared by all
conditions), made with jaxent DataSplitter.sequence_cluster_stratified_split.

Why segments: the residue table spreads each fragment's single measured rate over the residues it covers, so residues of
one fragment segment are one measurement; splitting them across train/val would leak.  Segments = maximal runs of
consecutive residues whose reported k_obs is identical in every condition (data/_aSyn/aSyn_k_obs.csv); they are passed
to the splitter as ``groups``.

Rule (jaxent/src/data/splitting/split.py): k-means on segment start/end (n_clusters, low k), then within each cluster
the stratified_deterministic rule (sort segments by Tris_only mean ln PF, n_strata = randint(2, max(2, n//5)),
alternate strata), one seeded random stream.  n_clusters = 1 is the plain stratified_deterministic rule on segments
(reproduces stratified_segment_noNtip).  Seeds follow common.loading.run_data_splits: seed = 42 * split_idx; splitter
settings as run_data_splits for the aSyn PFs (train_size 0.5, centrality off, check_trim, peptide_trim 0,
min_split_size 4, remove_overlap).
The N-tip residues 2-9 are excluded (user decision 2026-11-12).  Membership comes from Tris_only and the same residues
are written for every condition (values from each condition's own targets), with the measured-sigma precision copied
from sequence_cluster_noNtip.

  python jaxent/examples/4_aSyn/fitting/make_stratified_segment_splits_aSyn.py --n-clusters 3 --name seqclu3_strat_segment_noNtip
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import jaxent.src.interfaces.topology as pt
from jaxent.src.custom_types.datapoint import ExpD_Datapoint
from jaxent.src.custom_types.HDX import HDX_protection_factor
from jaxent.src.data.loader import ExpD_Dataloader
from jaxent.src.data.splitting.split import DataSplitter

HERE = Path(__file__).resolve().parent
SPLITS = HERE / "_datasplits"
DATA = HERE.parent / "data" / "_aSyn"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
REFERENCE = "Tris_only"
EXCLUDE = set(range(2, 10))
N_SPLITS = 3


def segments():
    ko = pd.read_csv(DATA / "aSyn_k_obs.csv", skiprows=1)
    ko = ko.sort_values("Amino acid residues")
    cols = [c for c in ko.columns if c != "Amino acid residues"]
    v = ko[cols].to_numpy(float); r = ko["Amino acid residues"].astype(int).to_numpy()
    brk = np.r_[True, (np.any(v[1:] != v[:-1], axis=1)) | (np.diff(r) != 1)]
    return dict(zip(r.tolist(), np.cumsum(brk).tolist()))


def load_condition(cond):
    top = pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")
    df = pd.read_csv(DATA / f"aSyn_PF_{cond}.csv")
    if len(top) != len(df):
        raise ValueError(f"{cond}: topology/csv length mismatch")
    return top, df


def split_reference(seg, n_clusters, k):
    """train residue set for split k, from DataSplitter on the reference condition (residues 2-9 removed)."""
    data = ExpD_Datapoint.load_list_from_files(json_path=DATA / f"aSyn_PF_{REFERENCE}.json",
                                               csv_path=DATA / f"aSyn_PF_{REFERENCE}.csv",
                                               datapoint_class=HDX_protection_factor)
    data = [d for d in data if int(d.top.residues[0]) not in EXCLUDE]
    splitter = DataSplitter(dataset=ExpD_Dataloader(data=data), common_residues={d.top for d in data},
                            train_size=0.5, peptide_trim=0, centrality=False, check_trim=True,
                            random_seed=42 * k, min_split_size=4)
    train, val = splitter.sequence_cluster_stratified_split(
        n_clusters=n_clusters, remove_overlap=True, groups=lambda d: seg[int(d.top.residues[0])])
    tr = {int(d.top.residues[0]) for d in train}; va = {int(d.top.residues[0]) for d in val}
    every = {int(d.top.residues[0]) for d in data}
    if tr & va or (tr | va) != every:
        raise ValueError(f"split {k}: train/val do not partition the residues ({len(tr)}+{len(va)} vs {len(every)})")
    return tr, splitter.last_cluster_strata, splitter.random_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-clusters", type=int, default=3)
    ap.add_argument("--name", default=None, help="default: seqclu<k>_strat_segment_noNtip")
    ap.add_argument("--precision-from", default="sequence_cluster_noNtip")
    ap.add_argument("--out-root", type=Path, default=SPLITS,
                    help="write <out-root>/<condition>/<name> (default: fitting/_datasplits)")
    ap.add_argument("--precision-root", type=Path, default=SPLITS,
                    help="copy the precision files from <precision-root>/<condition>/<precision-from> "
                         "(default: fitting/_datasplits)")
    args = ap.parse_args()
    name = args.name or f"seqclu{args.n_clusters}_strat_segment_noNtip"
    seg = segments()
    top_ref, df_ref = load_condition(REFERENCE)
    res_ref = [int(t.residues[0]) for t in top_ref]
    keep = [i for i, r in enumerate(res_ref) if r not in EXCLUDE]
    seg_of = {res_ref[i]: seg[res_ref[i]] for i in keep}
    val_ref = {res_ref[i]: float(df_ref["0"].iloc[i]) for i in keep}
    info = dict(rule="DataSplitter.sequence_cluster_stratified_split, groups = fragment segments",
                n_clusters=args.n_clusters, reference=REFERENCE, excluded_residues=sorted(EXCLUDE),
                n_segments=len(set(seg_of.values())), n_residues=len(keep), splits={})
    assign, strata = {}, {}
    for k in range(N_SPLITS):
        tr, strata[k], seed_used = split_reference(seg, args.n_clusters, k)
        assign[k] = {r: r in tr for r in seg_of}
        ntr = len(tr)
        info["splits"][f"{k:03d}"] = dict(seed=42 * k, seed_used=seed_used, clusters=strata[k], n_train_residues=ntr,
                                          n_val_residues=len(seg_of) - ntr,
                                          n_train_segments=len({seg_of[r] for r in tr}),
                                          n_val_segments=len({seg_of[r] for r in seg_of if r not in tr}))
        print(f"split {k:03d}: train {ntr} res, val {len(seg_of) - ntr} res; "
              + "; ".join(f"{c.get('span')} n={c['n_groups']} strata={c['n_strata']}" for c in strata[k]))
    for cond in CONDITIONS:
        top, df = load_condition(cond)
        res = [int(t.residues[0]) for t in top]
        if res != res_ref:
            raise ValueError(f"{cond}: residue list differs from {REFERENCE}")
        out = args.out_root / cond / name
        for k in range(N_SPLITS):
            d = out / f"split_{k:03d}"; d.mkdir(parents=True, exist_ok=True)
            for part, want in (("train", True), ("val", False)):
                idx = [i for i in keep if assign[k][res[i]] is want]
                pt.PTSerialiser.save_list_to_json([top[i] for i in idx], d / f"{part}_topology.json")
                df.iloc[idx].to_csv(d / f"{part}_dfrac.csv", index=False)
        src = args.precision_root / cond / args.precision_from
        for f in ("precision_measured.npz", "precision_measured_sigma.csv"):
            shutil.copy2(src / f, out / f)
        (out / "split_info.json").write_text(json.dumps(info, indent=2))
    plot(assign, val_ref, seg_of, strata, args.out_root / REFERENCE / name / "stratified_splits.png", name)


def plot(assign, val_ref, seg_of, strata, path, name):
    fig, axes = plt.subplots(N_SPLITS, 2, figsize=(13, 2.6 * N_SPLITS), gridspec_kw=dict(width_ratios=[3, 1]))
    r = np.array(sorted(val_ref)); y = np.array([val_ref[x] for x in r])
    for k in range(N_SPLITS):
        tr = np.array([assign[k][x] for x in r])
        ax = axes[k, 0]
        ax.scatter(r[tr], y[tr], s=12, c="#1f77b4", label="train"); ax.scatter(r[~tr], y[~tr], s=12, c="#d62728", label="val")
        ax.axvspan(114, 140, color="0.94", zorder=0); ax.set_ylabel(f"split {k:03d}\nTris ln PF")
        for c in strata[k]:
            if "span" in c:
                ax.axvline(c["span"][0] - 0.5, color="k", lw=0.6, ls="--")
        cov = [f"{lo}-{hi}: val {sum(not assign[k][x] for x in r if lo <= x <= hi)}/{sum(lo <= x <= hi for x in r)}"
               for lo, hi in ((10, 49), (50, 113), (114, 140))]
        ax.set_title("   ".join(cov), fontsize=8, loc="right")
        axes[k, 1].hist([y[tr], y[~tr]], bins=15, color=["#1f77b4", "#d62728"], label=["train", "val"])
        if k == 0:
            ax.legend(fontsize=7); axes[k, 1].legend(fontsize=7)
    axes[-1, 0].set_xlabel("residue (grey = tail)"); axes[-1, 1].set_xlabel("Tris ln PF")
    fig.suptitle(f"{name}: segment-grouped splits (shared across conditions); dashed = sequence-cluster starts", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
