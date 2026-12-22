#!/usr/bin/env python3
"""Hierarchical dG-derived MaxEnt references p0 for MoPrP (replaces the region-based study p0, 2026-11-18).

Why: the study p0 (q0_common.moprp_p0, indicator family 'A') assigns each HDX segment to a structural region.
In AF2_MSAss the alpha1 indicator (133-148 + 149-153 merged) fires only in PUF3/unfolded frames and is nested
inside the beta2 indicator, but carries a higher target (0.0115 vs 0.0054): jointly infeasible.  The dual sent
lambda to +-3e5 and zeroed all 10 PUF2 frames (p0 PUF2 = 0).

Here segments are typed by the Moulick et al. (2015) PUF assignment (d0_common.PUF1_TYPE / PUF2_TYPE /
GLOBAL_SEG) and opening is cumulative (EX2): a frame open at a deeper level is open at every shallower one.
  level 1  PUF1-type {127-132, 133-148, 197-204, 197-206, 217-223}   target = geometric mean p_open
  level 2  PUF2-type {149-153, 154-167, 155-162}
  level 3  global    {205-212}
(133-143 has no feature; 182-196 has no structural feature (one slow amide, alpha2); 204-224 phases unused.)
Variants (per-frame level indicators; jaxent.src.analysis.maxent_reference.nested_levels):
  hierC    local features with the clustering-rule thresholds; PUF3 signature (alpha1 displaced from the core)
           placed at the global level.  EXACTLY a function of the cluster labels -> p0 ~ target by construction.
  hierB    as hierC but alpha1 displacement at level 2 (sensitivity bound for the PUF3 placement).
  hierQ70  per-segment native-contact fraction Q_seg < 0.7 (study d2a, family B70); OR over each level's
           segments; not tied to the clustering thresholds.
Constraints whose indicator is constant are dropped (e.g. no level-3 frames in AF2_filtered); the remaining
set must pass the joint feasibility LP (margin > 0) and the Newton dual must converge.

Also writes analysis/state_ratios_cumulative.json: the recovery target in the cumulative convention from the
same segment dGs (Folded = 1 - t1, PUF1 = t1 - t2, PUF2 = t2 - t3, unfolded = t3), reported ALONGSIDE the
existing state_ratios.json target (two-state dG 2.2 / 3.1 kcal/mol), not replacing it.

Inputs (read-only): the recovery-gulf study (artifacts/recovery_gulf_20261103: d0_common seg table, frame
features, d2a_Q.npz).  Outputs (tracked): data/MoPrP_recipe_inputs/p0_hierarchy/<variant>/{logp0,indicators}_<ens>.txt,
data/MoPrP_recipe_inputs/p0_hierarchy/p0_hierarchy.json, analysis/state_ratios_cumulative.json.
  python jaxent/examples/2_CrossValidation/data/build_moprp_p0_hierarchy.py
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
REPO = EXPERIMENT.parents[2]
STUDY = REPO/"artifacts"/"recovery_gulf_20261103"
OUT = HERE/"MoPrP_recipe_inputs"/"p0_hierarchy"
CUM_TARGET = EXPERIMENT/"analysis"/"state_ratios_cumulative.json"
ENSEMBLES = ("AF2_MSAss", "AF2_filtered")
LEVEL_NAMES = ("PUF1-type", "PUF2-type", "global")
VARIANTS = ("hierC", "hierB", "hierQ70")
Q_OPEN = 0.7


def study():
    for sub in ("selgci", "dg"):
        sys.path.insert(0, str(STUDY/sub))
    import d0_common as D
    return D


def inr(x, lo, hi):
    return (x >= lo) & (x <= hi)


def level_open(D, ens, variant, levels):
    """Per-level (not yet cumulative) open indicators for one variant."""
    if variant == "hierQ70":
        Q = dict(np.load(Path(D.OUT)/"d2a_Q.npz"))
        return [np.any([Q[f"{ens}|{s}"] < Q_OPEN for s in segs], axis=0) for segs in levels]
    ff = D.frame_features(ens)
    b1d = ~(inr(ff.dih_b1_integrity_phi, -17, 15) & inr(ff.dih_b1_integrity_psi, -21, 30))
    a1d = ~(inr(ff.dih_a1_integrity_phi, -10, 10) & inr(ff.dih_a1_integrity_psi, -10, 10))
    b2d = ~(inr(ff.dih_b2_integrity_phi, -21, 21) & inr(ff.dih_b2_integrity_psi, -21, 21))
    b2x = ff.displacement_b2_vs_core > 0.25
    a1x = ff.displacement_a1_vs_a3 > 0.75
    ext = (inr(ff.displacement_b2_vs_core, 3.5, 20) | inr(ff.displacement_a1_vs_core, 5, 20)
           | inr(ff.displacement_a1_vs_a3, 10, 20))
    # (the study's core_open also had compactness_core > 0.5 A: it adds no frame beyond ext in either ensemble)
    if variant == "hierC":
        per = [b1d | a1d | b2d, b2x, a1x | ext]
    elif variant == "hierB":
        per = [b1d | a1d | b2d, b2x | a1x, ext]
    else:
        raise ValueError(variant)
    return [np.asarray(p, bool) for p in per]


def recovery_targets():
    from jaxent.examples.common.config import ExperimentConfig
    config = ExperimentConfig.from_yaml(str(EXPERIMENT/"config.yaml"))
    out = {}
    for name, path in (("state", EXPERIMENT/"analysis"/"state_ratios.json"), ("cumulative", CUM_TARGET)):
        pops = json.loads(path.read_text())["fractional_populations"]
        tgt = {n: pops.get(k, {}).get("fraction", 0.) for n, k in
               [("Folded", "folded"), ("PUF1", "PUF1"), ("PUF2", "PUF2"), ("PUF3", "PUF3"), ("unfolded", "unfolded")]}
        for n in config.scoring.state_mapping.values():
            tgt.setdefault(n, 0.)
        out[name] = tgt
    return out, config.scoring.state_mapping


def main():
    from jaxent.examples.common.analysis.clustering import calculate_recovery_percentage
    from jaxent.src.analysis.maxent_reference import joint_feasibility_margin, maxent_reference, nested_levels
    D = study()
    T = D.seg_table().set_index("seg")
    levels = (list(D.PUF1_TYPE), list(D.PUF2_TYPE), [D.GLOBAL_SEG])
    gm = lambda segs: float(np.exp(np.mean(np.log([T.loc[s, "p_open"] for s in segs]))))
    t = np.array([gm(s) for s in levels])
    # cumulative-convention recovery target from the same segment dGs
    cum = dict(folded=1-t[0], PUF1=t[0]-t[1], PUF2=t[1]-t[2], PUF3=0.0, unfolded=t[2])
    CUM_TARGET.write_text(json.dumps(dict(
        description="MoPrP recovery target, cumulative EX2 convention: geometric-mean segment opening "
                    "probabilities per PUF level (Moulick 2015 Table 1 via the recovery-gulf study seg table) read "
                    "as P(open at level k) = P(state at level >= k).  Companion to state_ratios.json (two-state "
                    "dG 2.2 / 3.1), not a replacement.  Written by data/build_moprp_p0_hierarchy.py.",
        level_targets=dict(zip(LEVEL_NAMES, t.tolist())), level_segments=dict(zip(LEVEL_NAMES, levels)),
        fractional_populations={k: dict(fraction=v, percentage=100*v) for k, v in cum.items()}), indent=2))
    targets, mapping = recovery_targets()
    sources = [STUDY/"dg"/"d0_common.py", STUDY/"dg"/"d2a_Q.npz", STUDY/"gci2"/"c0_common.py"]
    meta = dict(description=__doc__.split("\n\n")[0], level_names=LEVEL_NAMES, level_segments=levels,
                level_targets=t.tolist(), q_open_threshold=Q_OPEN,
                study_sha256={str(p.relative_to(STUDY)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                built_utc=datetime.now(timezone.utc).isoformat(), variants={})
    for v in VARIANTS:
        (OUT/v).mkdir(parents=True, exist_ok=True)
        meta["variants"][v] = {}
        for ens in ENSEMBLES:
            lab = np.asarray(D.assign(ens))
            L = np.array(nested_levels(level_open(D, ens, v, levels)))
            keep = [k for k in range(3) if 0 < L[k].sum() < L.shape[1]]
            margin = joint_feasibility_margin(L[keep], t[keep])
            if not margin > 1e-9:
                raise SystemExit(f"{v} {ens}: constraints not jointly feasible (margin {margin})")
            ref = maxent_reference(L[keep], t[keep])
            if not ref.success or ref.max_abs_err > 1e-9:
                raise SystemExit(f"{v} {ens}: MaxEnt solve failed (err {ref.max_abs_err:.2e})")
            p0 = ref.p0
            np.savetxt(OUT/v/f"logp0_{ens}.txt", ref.log_p0, fmt="%.17g",
                       header=f"log p0 per frame, {ens}, {v} ({len(p0)} frames); build_moprp_p0_hierarchy.py")
            np.savetxt(OUT/v/f"indicators_{ens}.txt", L[keep], fmt="%.17g",
                       header=f"cumulative level indicators, {ens}, {v}: rows = {[LEVEL_NAMES[k] for k in keep]}")
            pops = {mapping[i]: float(p0[lab == i].sum()) for i in sorted(mapping)}
            rec = {k: float(calculate_recovery_percentage(lab, p0, tg, mapping)) for k, tg in targets.items()}
            frames = {LEVEL_NAMES[k]: {mapping[i]: int(((L[k] > 0) & (lab == i)).sum()) for i in sorted(mapping)
                                       if ((L[k] > 0) & (lab == i)).sum()} for k in range(3)}
            meta["variants"][v][ens] = dict(
                constraints=[LEVEL_NAMES[k] for k in keep], dropped=[LEVEL_NAMES[k] for k in range(3) if k not in keep],
                targets=t[keep].tolist(), lam=ref.lam.tolist(), achieved=ref.achieved.tolist(),
                feasibility_margin=margin, open_frames_by_state=frames, p0_populations=pops,
                p0_recovery_state_target=rec["state"], p0_recovery_cumulative_target=rec["cumulative"],
                p0_ESS=float(1/np.sum(p0**2)/len(p0)), p0_n_zero=int(np.sum(p0 == 0)))
            print(f"{v:8s} {ens:12s} kept {meta['variants'][v][ens]['constraints']} lam {np.round(ref.lam, 3)} "
                  f"margin {margin:.3f} | p0 % " + " ".join(f"{k} {100*x:.2f}" for k, x in pops.items())
                  + f" | rec {rec['state']:.1f} (cum {rec['cumulative']:.1f}) ESS {1/np.sum(p0**2)/len(p0):.2f}")
    (OUT/"p0_hierarchy.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT} and {CUM_TARGET}")


if __name__ == "__main__":
    main()
