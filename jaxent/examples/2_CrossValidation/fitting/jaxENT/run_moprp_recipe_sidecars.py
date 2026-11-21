#!/usr/bin/env python3
"""MoPrP recipe campaign through the native jaxent pipeline (both ensembles, block folds, S grid, two KL arms).

Purpose: run the validated MoPrP recipe (docs/recovery_gulf_20261103/selgci; docs/averaging_mode_soft_regression.md
"Recovery-gulf diagnosis and validated MoPrP recipe") through first-party jaxent fitting, so the study's NumPy/SciPy
results can be reproduced -- or the pipeline gap isolated -- with the pipeline's own optimiser, histories and
checkpoints.  Modelled on run_moprp_policy_sidecars.py (same template opt_config, worker/taskset execution,
row-normalised maps) and 4_aSyn/fitting/run_asyn_uptake_sidecars.py (sigma loss, block folds, k_int scaling).
The policy-sidecar runner cannot express this campaign unchanged: it hard-codes eye-MSE (no sigma), the
sequence_cluster/spatial splits, uniform-start MaxEnt only and the unscaled features.

Pipeline pieces used unchanged: common.optimization.run_optimization (compiled), the BV_model standard uptake
forward with frame_averaging_mode="rate" and bc 0.35 / bh 2.0 FIXED, loss "hdx_uptake_sigma_MSE_loss" with a
diagonal per-peptide precision passed via OptimizationConfig.covariance_matrix_path (trace-normalised by the
loader), the rate-sidecar template opt_config (Adam, lr 1.0, EMA 0.5, forward_model_scaling 1000, convergence
thresholds 1e-1..1e-8), HDF5 histories, normalize_sparse_map_rows=True with the proline check.

Recipe inputs (prepare phase, frozen in <output>/):
  * features: _featurise_a101_k109 (97 residues, A101 included, 109-construct k_int in min^-1) copied per ensemble
    with k_int scaled by exp(-delta), delta = pop/p1_models.json 'shift_clamp0|matched' (-3.108 MSAss,
    -3.174 Filtered).  NOTE: this is lnPF + delta WITHOUT the study's floor max(lnPF + delta, 0) (21-22 % of
    residue x frame cells are clamped in the study); the analysis quantifies the effect with NumPy references.
  * data: all 14 peptides x 15 timepoints (moprp.dexp), peptide_trim 2, fragment_index = dexp column order.
  * sigma: per-peptide pooled sigma_p = max(sqrt(mean_t (1/weights)^2), 0.0586) (selgci q0 MoPrP floor=True);
    precision diag(1/sigma_p^2) over the 14 fragments.
  * folds (--split-type):
      blocks (default): the study's three contiguous 2-fold block splits (q0_common.moprp_splits, 6 folds):
        cut45|60, cut31|32, cut75|75; train on one block, validate on the other.
      sequence_cluster_stratified: DataSplitter.sequence_cluster_stratified_split, k = 3 sequence clusters,
        peptide_disjoint=True (each peptide in exactly one set; overlapping train/val peptides may share residues,
        as in the block folds), min_split_size 4; seeds 42*k drawn until 3 DISTINCT train sets (with 14 peptides
        every cluster has 2 strata, so seeds often repeat a partition or give its mirror; mirrors are kept).
        Written to datasplits/sequence_cluster_stratified/{split_00k, folds.json} at prepare.
  * delta and p0 (arm kl_dg_p0*): read from the TRACKED data/MoPrP_recipe_inputs/ (logp0_<ens>.txt,
    recipe_inputs.json), exported once from the study (--phase export-inputs: dg T2 'A|S11|exact' MaxEnt
    reference via q0_common.moprp_p0, delta from pop/p1_models.json).  When the study artifacts are present,
    prepare cross-checks the tracked inputs against them; otherwise it runs from the tracked inputs alone.

Arms (frame regulariser slot):
  * maxent_uniform: the pipeline's standard maxent_convexKL_loss = KL(p0 || w) with p0 = uniform (the initial
    weights), start uniform.
  * kl_dg_p0: KL(w || p0) with the dG-derived p0 via run_optimization(frame_regularizer=(name,
    common.losses.maxent_reverse_KL_logp0_loss, log_p0, 1/S_p)), start at p0 (initial_frame_weights=p0).
  * kl_dg_p0_adam0.1 (the recipe arm): identical to kl_dg_p0 except that the inner Adam step is 0.1
    (OptimizationConfig.inner_step_size; the configured learning rate only pre-scales the gradient, to which Adam
    is invariant).  Until 2026-11-14 this was emulated by wrapping optax.adam in the worker process; the option
    gives the same update (lr 0.1 inside the base optimiser).

Strength mapping (derivation in _parity_20261106/REPORT.md): the pipeline minimises
  1000 * [ L_sigma(w) + KL/S_p ],  L_sigma = 1/2 * H * chi2_train(w),  H = n_train / sum_train 1/sigma_p^2,
and Simulation.initialise (jaxent/src/models/core.py:83) renormalises the slot weights [1, 1/S_p] to sum 1, so the
total is 1000/(1 + S_p) * [S_p L_sigma + KL] = 500 H S_p/(1 + S_p) * [chi2_train + KL / S] with S = H S_p / 2
<=>  S_p = 2 S / H (per fold): same minimiser as the study objective, positive constant factor only.
Runs are indexed by the study scale S; maxent_scaling = S_p is stored in each spec.

Usage (repo root, .venv):
  python jaxent/examples/2_CrossValidation/fitting/jaxENT/run_moprp_recipe_sidecars.py --phase prepare
  python .../run_moprp_recipe_sidecars.py --phase fit --jobs 4
  python .../run_moprp_recipe_sidecars.py --phase fit --conv-check --jobs 4     # 20000-step subset
  python .../run_moprp_recipe_sidecars.py --phase prepare --output-dir <dir>      # then, cluster-stratified:
  python .../run_moprp_recipe_sidecars.py --phase fit --output-dir <dir> --split-type sequence_cluster_stratified \
      --arms kl_dg_p0_adam0.1 --jobs 10
  python .../run_moprp_recipe_sidecars.py --phase export-inputs     # refresh tracked p0/delta (needs artifacts/)
Selection/analysis: jaxent/examples/2_CrossValidation/analysis/select_moprp_recipe_sidecars.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
REPO = EXPERIMENT.parents[2]
DATA = EXPERIMENT/"data"/"_MoPrP"
SEQUENCE = DATA/"moprp.seq"
FEATURES_SRC = HERE/"_featurise_a101_k109"
STUDY = REPO/"artifacts"/"recovery_gulf_20261103"          # read-only study code/inputs (gitignored)
TEMPLATE = (HERE/"_moprp_policy_sidecars_rate_fresh_20261023/sequence_cluster/"
            "MoPrP_rate_AF2_filtered_MSE_maxent_sequence_cluster_split000_maxent1000/"
            "MoPrP_rate_AF2_filtered_MSE_maxent_sequence_cluster_split000_maxent1000_config.json")
DEFAULT_OUTPUT = HERE/"_moprp_recipe_sidecars_20261106"
ENSEMBLES = ("AF2_MSAss", "AF2_filtered")
ARMS = ("maxent_uniform", "kl_dg_p0", "kl_dg_p0_adam0.1")
ARM_INNER_STEP = {"kl_dg_p0_adam0.1": 0.1, "kl_u_adam0.1": 0.1, "kl_dgL_u_adam0.1": 0.1}   # OptimizationConfig.inner_step_size per arm (default 1.0)
# Averaging / online-BV variants of the recipe arm (2026-11-14), named <recipe>_<tag>:
#   frameuptake   frame_averaging_mode="frame_uptake" (BV fixed)
#   bvfree        bv_bc, bv_bh trainable, no penalty
#   bvL1_<l>, bvL2_<l>  bv_bc, bv_bh trainable with model_params_L1/L2_loss centred on 0.35 / 2.0, slot weight l
# delta (k_int scaling) is kept in every variant.
RECIPE_ARM = "kl_dg_p0_adam0.1"
BV_LAMBDAS = (0.001, 0.01, 0.1, 1.0)   # data loss ~0.01: lambda 1 already pins BV (smoke test)
EXTRA_ARMS = (f"{RECIPE_ARM}_frameuptake", f"{RECIPE_ARM}_bvfree",
              *(f"{RECIPE_ARM}_bv{fn}_{lam:g}" for fn in ("L1", "L2") for lam in BV_LAMBDAS))
# Median-calibrated BV priors (2026-11-16; jaxent.src.analysis.bv_calibration, inspection in
# calibrate_moprp_bv_prior.py), named <recipe>_cal-<source>-<approach>-<mode>[_bvL2_<l>]:
#   source   single = the topology structure MoPrP_max_plddt_4334.pdb (one frame; identical for both modes)
#            ens    = the ensemble itself at uniform weights, with the mode's own effective ln PF
#   approach offset = k_int * exp(-delta), bc/bh 0.35/2.0;  scale = bc, bh = s * 0.35, s * 2.0 (k_int unscaled)
#   mode     rate | frameuptake (frame_uptake averaging)
#   _bvL2_<l> bv_bc, bv_bh trainable, model_params_L2_loss centred on the calibrated bc/bh (delta stays fixed)
# The calibration matches median(ln PF_eff) over the residues with median.pfact > 0 to median(median.pfact > 0).
SINGLE_FEATURES = HERE/"_featurise_a101_k109_single4334"   # featurise_CrossVal_MSAss_Filtered.py --trajectory <pdb>
CAL_SOURCES = ("single", "ens")
CAL_APPROACHES = ("offset", "scale")
CAL_MODES = {"rate": "rate", "frameuptake": "frame_uptake"}
CAL_LAMBDAS = (0.01, 0.1)
CAL_ARMS = tuple(f"{RECIPE_ARM}_cal-{src}-{ap}-{mt}" + ("" if lam is None else f"_bvL2_{lam:g}")
                 for src in CAL_SOURCES for ap in CAL_APPROACHES for mt in CAL_MODES for lam in (None, *CAL_LAMBDAS))
# Start-point arms on the stage-1 single-structure priors (2026-11-17), named <base>_cal-single-<approach>-<mode>
# (RW only).  The recipe arm is regulariser KL(w || p0), start p0; these start at uniform weights:
#   kl_u_adam0.1      KL(w || uniform)/S  (maxent_reverse_KL_logp0_loss with log p0 = -log N)
#   kl_dgL_u_adam0.1  [KL(w || uniform) - lambda . <O>_w]/S, the p0 MaxEnt Lagrangian with its multipliers lambda
#                     fixed (common.losses.maxent_reverse_KL_lagrangian_loss; equals KL(w || p0) + const, so the
#                     same objective as the recipe arm, entered from uniform instead of p0)
START_BASES = {RECIPE_ARM: dict(regulariser="p0", start="p0"),
               "kl_u_adam0.1": dict(regulariser="uniform", start="uniform"),
               "kl_dgL_u_adam0.1": dict(regulariser="lagrangian", start="uniform")}
START_ARMS = tuple(f"{base}_cal-single-{ap}-{mt}" for base in START_BASES if base != RECIPE_ARM
                   for ap in CAL_APPROACHES for mt in CAL_MODES)
# Stage 2b (2026-11-18): frame-uptake averaging + offset, ensemble-calibrated prior, the three start/regulariser
# variants above, each RW only and RW + online BV with an L1 or L2 penalty (weight 0.1 or 1) centred on the
# calibrated bc/bh, named <base>_cal-ens-offset-frameuptake[_bvL<1|2>_<l>]
FU_BV = ("", *(f"_bv{fn}_{lam:g}" for fn in ("L1", "L2") for lam in (0.1, 1.0)))
FU_ARMS = tuple(f"{base}_cal-ens-offset-frameuptake{bv}" for base in START_BASES for bv in FU_BV)
# Hierarchical dG p0 variants (2026-11-18; data/build_moprp_p0_hierarchy.py, tracked in
# data/MoPrP_recipe_inputs/p0_hierarchy/<variant>/): segments typed PUF1 / PUF2 / global with cumulative opening.
#   hierC (cluster-rule features, PUF3 at the global level; label-equivalent), hierB (PUF3 at level 2),
#   hierQ70 (native-contact Q_seg < 0.7).  Arms, frame-uptake + offset (ensemble prior), RW only:
#   kl_<v>_p0_adam0.1   KL(w || p0_v), start p0_v       kl_<v>L_u_adam0.1   p0_v Lagrangian (lambda fixed), start uniform
P0_VARIANTS = ("hierC", "hierB", "hierQ70")
P0_HIERARCHY = EXPERIMENT/"data"/"MoPrP_recipe_inputs"/"p0_hierarchy"
for _v in P0_VARIANTS:
    START_BASES[f"kl_{_v}_p0_adam0.1"] = dict(regulariser="p0", start="p0", p0_variant=_v)
    START_BASES[f"kl_{_v}L_u_adam0.1"] = dict(regulariser="lagrangian", start="uniform", p0_variant=_v)
    ARM_INNER_STEP[f"kl_{_v}_p0_adam0.1"] = ARM_INNER_STEP[f"kl_{_v}L_u_adam0.1"] = 0.1
HIER_ARMS = tuple(f"{b}_cal-ens-offset-frameuptake" for v in P0_VARIANTS for b in (f"kl_{v}_p0_adam0.1", f"kl_{v}L_u_adam0.1"))
# Fixed-shell arms (2026-11-19): KL(w || p0_v), start p0_v, with the p0 level constraints held EXACTLY during the fit.
# The nested level indicators split the frames into shells (closed | PUF1-only | PUF2-type | global); holding
# <O>_w = t is the same as fixing each shell's total weight at its p0 mass, so only the weights within a shell are
# fitted (OptaxOptimizer frame_group_ids / frame_group_masses: within-shell gradient, then a minimum-KL retraction
# onto the shell masses after every step, i.e. the multipliers re-solved each step).  Named kl_<v>fix_p0_adam0.1.
for _v in P0_VARIANTS:
    START_BASES[f"kl_{_v}fix_p0_adam0.1"] = dict(regulariser="p0", start="p0", p0_variant=_v, fixed_shells=True)
    ARM_INNER_STEP[f"kl_{_v}fix_p0_adam0.1"] = 0.1
FIX_ARMS = tuple(f"kl_{v}fix_p0_adam0.1_cal-ens-offset-frameuptake" for v in P0_VARIANTS)
# Peptide-exclusion arms (2026-11-20): an arm name ending in _x<tag> drops the peptides of EXCLUDE[tag] from the
# training AND validation data of every fold (and from the fold's regulariser scale S_p).  xa2C: 60-74 and 68-75
# (mouse 182-197, alpha2 C-terminal half + alpha2-alpha3 loop), out of distribution for the forward model at pH 4
# (analysis/diagnose_moprp_peptide_push.py; docs/moprp_bv_prior_20261116 section 9).
EXCLUDE = {"xa2C": ("60-74", "68-75")}
XA2C_ARMS = tuple(f"{b}_cal-ens-offset-frameuptake_xa2C"
                  for b in (*(f"kl_{v}_p0_adam0.1" for v in P0_VARIANTS), "kl_u_adam0.1"))
# Soft level-restraint arms (2026-11-20): the p0 level constraints enter as measured free energies with errors
# instead of exact constraints.  m_k = <O_k>_w (O_k: variant v's cumulative level indicator), dG_k = -RT logit(m_k),
# restraint sum_k (dG_k - dG_k*)^2 / (2 sigma_k^2) (common.losses.level_logit_gaussian_loss) with
#   dG_k* = -RT logit(t_k), t_k the level target used for p0_v (p0_hierarchy.json, Moulick 2015 Table 1 segments),
#   sigma_k = the paper's measured dG_op errors: PUF1 +-0.2, PUF2 +-0.5 kcal/mol (user, 2026-11-20); the global
#   level (no measured error) is left out of the restraint (user, 2026-11-20).
# Slot weight 1/(T sum_p 1/sigma_p^2 over the fold's training peptides): the sigma-MSE data slot is
# L = (1/2) sum_p W_p sum_t r^2 / (n T) with trace-normalised W, so data slot + this slot = (chi2/2 + restraint)
# / (T sum 1/sigma^2), i.e. the restraint is a likelihood term on the same scale as chi2/2; S still sweeps the KL.
# Both pairings, as for the exact constraints (KL(w||p0) from p0 and the p0 Lagrangian from uniform):
#   kl_<v>soft_p0_adam0.1  KL(w || p0_v) + restraint, start p0_v
#   kl_<v>soft_u_adam0.1   KL(w || uniform) + restraint, start uniform (the dG levels enter once)
LEVEL_DG_SIGMA = {"PUF1-type": 0.2, "PUF2-type": 0.5}       # kcal/mol, Moulick et al. 2015 (dG_op 2.2 +- 0.2, 3.1 +- 0.5)
RT_KCAL = 1.98720425864083e-3*298.15                         # kcal/mol at 25 C (as the study's d0_common.RT)
for _v in P0_VARIANTS:
    START_BASES[f"kl_{_v}soft_p0_adam0.1"] = dict(regulariser="p0", start="p0", p0_variant=_v, soft_levels=True)
    START_BASES[f"kl_{_v}soft_u_adam0.1"] = dict(regulariser="uniform", start="uniform", p0_variant=_v,
                                                 soft_levels=True)
    ARM_INNER_STEP[f"kl_{_v}soft_p0_adam0.1"] = ARM_INNER_STEP[f"kl_{_v}soft_u_adam0.1"] = 0.1
SOFT_ARMS = tuple(f"kl_{v}soft_{r}_adam0.1_cal-ens-offset-frameuptake" for v in P0_VARIANTS for r in ("p0", "u"))
# Soft restraint + KL(w||uniform) with 60-74 / 68-75 out of training and validation (2026-11-21): can the measured
# dG levels alone pull the ensemble once the out-of-distribution peptides no longer drive the weights?
SOFT_XA2C_ARMS = tuple(f"kl_{v}soft_u_adam0.1_cal-ens-offset-frameuptake_xa2C" for v in P0_VARIANTS)
ALL_ARMS = (ARMS + EXTRA_ARMS + CAL_ARMS + START_ARMS + tuple(a for a in FU_ARMS if a not in CAL_ARMS) + HIER_ARMS
            + FIX_ARMS + XA2C_ARMS + SOFT_ARMS + SOFT_XA2C_ARMS)
RECIPE_INPUTS = EXPERIMENT/"data"/"MoPrP_recipe_inputs"   # tracked delta + dG p0 (exported from STUDY)
SPLIT_TYPES = ("blocks", "sequence_cluster_stratified")
N_CLUSTERS = 3
N_STRAT_FOLDS = 3
MIN_SPLIT_SIZE = 4
BC, BH = 0.35, 2.0
PEPTIDE_TRIM = 2
SIGMA_FLOOR = 0.0586
# study scale S grid (chi2/cell + KL/S): the selgci q1 grid logspace(-3.5, 0.5, 33) for both arms (S = 0 is the
# prior itself and is scored without a fit).  maxent_uniform's KL(u||w) lets ESS fall faster (~1 % at S = 1).
S_GRID = {arm: tuple(float(x) for x in np.logspace(-3.5, 0.5, 33)) for arm in ALL_ARMS}
CONV_CHECK_STEPS = 20000


def block_folds(labels):
    """q0_common.moprp_splits(): (split, held-out label, train rows, val rows), 6 folds."""
    end = [int(lab.split("-")[1]) for lab in labels]
    blocks = {"cut45|60": ([i for i, e in enumerate(end) if e <= 45], "N 5-45", "C 60-101"),
              "cut31|32": ([i for i, e in enumerate(end) if e <= 31], "N 5-31", "C 32-101"),
              "cut75|75": ([i for i, e in enumerate(end) if e <= 75], "N 5-75", "C 75-101")}
    out = []
    for name, (a, la, lb) in blocks.items():
        b = [i for i in range(len(labels)) if i not in a]
        out.append((name, la, b, a))
        out.append((name, lb, a, b))
    return out


def folds_for(output_dir, split_type, labels=None):
    """(split, held-out label, train rows, val rows) per fold; rows index the dexp peptides."""
    if split_type == "blocks":
        return block_folds(labels if labels is not None else source_data()[3])
    if split_type not in SPLIT_TYPES:
        raise ValueError(f"unknown split type {split_type}")
    rec = json.loads((Path(output_dir)/"datasplits"/split_type/"folds.json").read_text())
    return [(f["split"], f["heldout"], f["train_rows"], f["val_rows"]) for f in rec]


def lagrangian_logp0(lam, O):
    """log p0 of the uniform-base MaxEnt tilt p0 ∝ exp(lambda.O) (as q0_common.moprp_p0), float64."""
    from scipy.special import logsumexp
    z = -np.log(O.shape[1]) + np.asarray(lam, float) @ np.asarray(O, float)
    return z - logsumexp(z)


def load_p0_lagrangian(meta):
    """Tracked p0 Lagrangian per ensemble: {ens: (lambda (n_s,), indicators O (n_s, n_frames), constraints)}."""
    out = {}
    for e in ENSEMBLES:
        O = np.atleast_2d(np.loadtxt(RECIPE_INPUTS/f"p0_indicators_{e}.txt", dtype=float))
        m = meta["ensembles"][e]
        out[e] = (np.asarray(m["p0_lambda"], float), O, m["p0_constraints"])
    return out


def load_recipe_inputs():
    """Tracked delta / dG p0: ({ens: delta}, {ens: logp0}, recipe_inputs.json)."""
    meta = json.loads((RECIPE_INPUTS/"recipe_inputs.json").read_text())
    delta = {e: float(meta["ensembles"][e]["delta"]) for e in ENSEMBLES}
    logp0 = {e: np.loadtxt(RECIPE_INPUTS/f"logp0_{e}.txt", dtype=float) for e in ENSEMBLES}
    return delta, logp0, meta


def split_exclusion(arm):
    """(arm without its _x<tag> suffix, excluded peptide labels)."""
    stem, sep, tag = arm.rpartition("_")
    if sep and tag in EXCLUDE:
        return stem, EXCLUDE[tag]
    return arm, ()


def excluded_rows(arm, labels=None):
    """dexp row indices of the peptides an arm excludes."""
    labels = source_data()[3] if labels is None else labels
    return [labels.index(p) for p in split_exclusion(arm)[1]]


def arm_settings(arm):
    """Fitting settings encoded by an arm name (see EXTRA_ARMS)."""
    arm, excluded = split_exclusion(arm)
    out = _arm_settings(arm)
    out["exclude_peptides"] = excluded
    return out


def _arm_settings(arm):
    dg = arm.startswith("kl_dg_p0")
    out = dict(frame_averaging_mode="rate", inner_step_size=ARM_INNER_STEP.get(arm, 1.0), bv_trainable=False,
               bv_reg=None, bv_lambda=0.0, bv_prior=None, regulariser="p0" if dg else "convexKL_uniform",
               start="p0" if dg else "uniform", p0_variant=None, fixed_shells=False,
               soft_levels=False)
    base = next((b for b in START_BASES if arm.startswith(b+"_")), None)
    if base is not None:
        tag = arm[len(base)+1:]
        out.update(inner_step_size=ARM_INNER_STEP[base], **START_BASES[base])
        if base != RECIPE_ARM and not tag.startswith("cal-"):
            raise ValueError(f"unknown arm {arm}")
        if tag.startswith("cal-"):
            cal, _, bv = tag.partition("_")
            _, src, ap, mt = cal.split("-")
            if src not in CAL_SOURCES or ap not in CAL_APPROACHES or mt not in CAL_MODES:
                raise ValueError(f"unknown arm {arm}")
            out.update(bv_prior=(src, ap), frame_averaging_mode=CAL_MODES[mt])
            if bv:
                fn, lam = bv[2:].split("_")
                if fn not in ("L1", "L2"):
                    raise ValueError(f"unknown arm {arm}")
                out.update(bv_trainable=True, bv_reg=fn, bv_lambda=float(lam))
        elif tag == "frameuptake":
            out["frame_averaging_mode"] = "frame_uptake"
        elif tag == "bvfree":
            out["bv_trainable"] = True
        elif tag.startswith("bvL"):
            fn, lam = tag[2:].split("_")
            out.update(bv_trainable=True, bv_reg=fn, bv_lambda=float(lam))
        else:
            raise ValueError(f"unknown arm {arm}")
    elif arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    return out


def is_baseline(arm):
    """Rate averaging, production delta, BV fixed (the objective the NumPy reference solver reproduces)."""
    st = arm_settings(arm)
    return st["frame_averaging_mode"] == "rate" and not st["bv_trainable"] and st["bv_prior"] is None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def fitting_code_sha256():
    paths = list((REPO/"jaxent/src").rglob("*.py"))
    common = REPO/"jaxent/examples/common"
    paths += [common/n for n in ("optimization.py", "config.py", "loading.py", "losses.py", "uptake_models.py")]
    paths += [Path(__file__)]
    return {str(p.relative_to(REPO)): digest(p) for p in sorted(set(paths))}


def git_head():
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip())
        return dict(head=head, dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(head="unknown", dirty=None)


def source_data():
    """dexp (14, 15), weights (14, 15) [1/sigma per cell], segments, labels, times (min)."""
    dexp = np.loadtxt(DATA/"moprp.dexp")[:, 1:].T
    wts = np.loadtxt(DATA/"moprp.weights")[:, 1:].T
    segs = np.loadtxt(DATA/"_output"/"MoPrP_segments.txt", dtype=int)
    labels = [f"{s}-{e}" for s, e in segs]
    times = np.loadtxt(DATA/"moprp.times")[1:]*60.0
    return dexp, wts, segs, labels, times


def sigma_pep(wts):
    return np.maximum(np.sqrt(np.mean((1.0/wts)**2, 1)), SIGMA_FLOOR)


def strength_for(S, train_rows, sig):
    """pipeline maxent_scaling S_p for study scale S on a fold (S_p = 2 S / H, H = n / sum 1/sigma^2)."""
    H = len(train_rows)/np.sum(1.0/sig[train_rows]**2)
    return 2.0*S/H


# ============================================================================ specs
@dataclass(frozen=True)
class RunSpec:
    ensemble: str
    arm: str
    split_idx: int
    s_index: int
    S: float              # study scale (chi2/cell + KL/S)
    maxent_scaling: float  # pipeline S_p (KL weight 1/S_p)
    n_steps: int
    output_dir: str
    frame_averaging_mode: str = "rate"
    normalize_sparse_map_rows: bool = True
    split_type: str = "blocks"

    @property
    def run_id(self):
        tag = "" if self.n_steps == 5000 else f"_n{self.n_steps}"
        return (f"MoPrP_{self.frame_averaging_mode}_{self.ensemble}_sigMSE_{self.arm}_{self.split_type}_split{self.split_idx:03d}"
                f"_S{self.s_index:02d}_{self.S:.4g}{tag}")

    @property
    def run_dir(self):
        return Path(self.output_dir)/"runs"/self.ensemble/self.arm/f"split{self.split_idx:03d}"/self.run_id

    @property
    def history_path(self):
        return self.run_dir/f"{self.run_id}_results.hdf5"

    @property
    def config_path(self):
        return self.run_dir/f"{self.run_id}_config.json"

    @property
    def features_dir(self):
        prior = arm_settings(self.arm)["bv_prior"]
        if prior is None:
            return Path(self.output_dir)/"features"
        return Path(self.output_dir)/"features"/f"cal-{prior[0]}-{prior[1]}-{self.frame_averaging_mode}"

    @property
    def bv_prior(self):
        """(bc, bh, delta) of the arm's calibrated prior (bv_priors.json), or the production (BC, BH, delta)."""
        prior = arm_settings(self.arm)["bv_prior"]
        if prior is None:
            return BC, BH, None
        p = json.loads((Path(self.output_dir)/"bv_priors.json").read_text())
        v = p["priors"][f"cal-{prior[0]}-{prior[1]}"][self.ensemble][self.frame_averaging_mode]
        return v["bv_bc"], v["bv_bh"], v["delta"]

    @property
    def datasplit_dir(self):
        return Path(self.output_dir)/"datasplits"

    @property
    def precision_path(self):
        return self.datasplit_dir/"precision_sigma_floor.npz"

    @property
    def p0_dir(self):
        """<out>/p0 for the study dG p0, <out>/p0/<variant> for a hierarchical p0 variant."""
        v = arm_settings(self.arm)["p0_variant"]
        return Path(self.output_dir)/"p0"/(v or "")

    @property
    def p0_path(self):
        return self.p0_dir/f"logp0_{self.ensemble}.npz"

    @property
    def lagrangian_path(self):
        return self.p0_dir/f"lagrangian_{self.ensemble}.npz"


def build_specs(output_dir, ensembles=ENSEMBLES, arms=ARMS, splits=None, n_steps=5000, s_subset=None,
                split_type="blocks"):
    dexp, wts, segs, labels, _ = source_data()
    sig = sigma_pep(wts)
    folds = folds_for(output_dir, split_type, labels)
    splits = range(len(folds)) if splits is None else splits
    specs = []
    for ens in ensembles:
        for arm in arms:
            drop = excluded_rows(arm, labels)
            for k in splits:
                tr = [i for i in folds[k][2] if i not in drop]
                for i, S in enumerate(S_GRID[arm]):
                    if s_subset is not None and (arm, i) not in s_subset:
                        continue
                    specs.append(RunSpec(ensemble=ens, arm=arm, split_idx=k, s_index=i, S=S,
                                         maxent_scaling=float(strength_for(S, tr, sig)), n_steps=n_steps,
                                         output_dir=str(output_dir), split_type=split_type,
                                         frame_averaging_mode=arm_settings(arm)["frame_averaging_mode"]))
    if len({s.run_id for s in specs}) != len(specs):
        raise ValueError("duplicate run ids")
    return specs


# ============================================================================ prepare
def study_module():
    """The study's selgci q0_common (read-only), or None when artifacts/ is absent."""
    if not (STUDY/"selgci"/"q0_common.py").exists():
        return None
    sys.path.insert(0, str(STUDY/"selgci"))
    import q0_common as Q
    return Q


def export_inputs():
    """Write the tracked recipe inputs (delta, dG p0 and its reference scores) from the study artifacts."""
    Q = study_module()
    if Q is None:
        raise SystemExit(f"study artifacts not found under {STUDY}")
    models = json.loads((STUDY/"pop"/"p1_models.json").read_text())
    sources = [STUDY/"pop"/"p1_models.json", STUDY/"dg"/"d2_indicators.npz", STUDY/"selgci"/"q0_common.py"]
    meta = dict(description="MoPrP recipe inputs: BV shift delta (k_int * exp(-delta)) and the dG-derived MaxEnt "
                            "reference p0 (log space) per ensemble, exported from the recovery-gulf study.",
                delta_source="pop/p1_models.json '<ens>|shift_clamp0|matched' delta",
                p0_source="selgci/q0_common.moprp_p0(ens): dg T2 'A|S11|exact' MaxEnt reference",
                study_dir=str(STUDY.relative_to(REPO)), study_sha256={str(p.relative_to(STUDY)): digest(p) for p in sources},
                exported_utc=datetime.now(timezone.utc).isoformat(), ensembles={})
    RECIPE_INPUTS.mkdir(parents=True, exist_ok=True)
    for ens in ENSEMBLES:
        logp0, info = Q.moprp_p0(ens)
        logp0 = np.asarray(logp0, float)
        m = Q.MoPrP(ens, floor=True)
        path = RECIPE_INPUTS/f"logp0_{ens}.txt"
        if path.exists() and not np.array_equal(np.loadtxt(path, dtype=float), logp0):
            raise SystemExit(f"{path} exists with different values; not overwriting")
        np.savetxt(path, logp0, fmt="%.17g", header=f"log p0 per frame, {ens} ({len(logp0)} frames); {meta['p0_source']}")
        # the p0 Lagrangian: indicators O (one row per kept constraint; merged segments share one indicator) and
        # the solved multipliers lambda, with log p0 = lambda.O - log N - log Z checked here
        ind = dict(np.load(STUDY/"dg"/"d2_indicators.npz"))
        O = np.array([ind[f"{ens}|{c.split('+')[0]}|A"] for c in info["constraints"]], dtype=float)
        lam = np.asarray(info["lam"], float)
        if not np.allclose(lagrangian_logp0(lam, O), logp0, rtol=0, atol=1e-9):
            raise SystemExit(f"{ens}: exported indicators/lambda do not reproduce log p0")
        np.savetxt(RECIPE_INPUTS/f"p0_indicators_{ens}.txt", O, fmt="%.17g",
                   header=f"p0 MaxEnt indicators o_s(frame), {ens}: rows = {info['constraints']}")
        meta["ensembles"][ens] = dict(delta=float(models[f"{ens}|shift_clamp0|matched"]["delta"]), n_frames=len(logp0),
                                      p0_recovery=float(m.recovery(np.exp(logp0))), p0_ESS=float(Q.ess(np.exp(logp0))),
                                      uniform_recovery=float(m.recovery(np.full(m.nF, 1/m.nF))),
                                      p0_constraints=info["constraints"], p0_dropped=info["dropped"],
                                      p0_n_zero=int(np.sum(np.exp(logp0) == 0)), p0_lambda=lam.tolist(),
                                      p0_targets=list(map(float, info["targets"])),
                                      p0_achieved=list(map(float, info["achieved"])))
    write_json(RECIPE_INPUTS/"recipe_inputs.json", meta)
    print(f"[export-inputs] wrote {RECIPE_INPUTS}", flush=True)


def stratified_folds(data, labels, sig):
    """Peptide-disjoint sequence-cluster stratified folds: seeds 42*k until N_STRAT_FOLDS distinct train sets."""
    from jaxent.examples.common import loading
    from jaxent.src.data.loader import ExpD_Dataloader
    from jaxent.src.data.splitting.split import DataSplitter
    tops = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for ens in ENSEMBLES:
            tops[ens] = sorted(str(t) for t in loading.load_features_and_topology(str(FEATURES_SRC), ens)[1])
        _, topology = loading.load_features_and_topology(str(FEATURES_SRC), ENSEMBLES[0])
    if tops[ENSEMBLES[0]] != tops[ENSEMBLES[1]]:
        raise ValueError("ensembles have different feature topologies")
    folds, seen = [], set()
    for k in range(50):
        sp = DataSplitter(train_size=0.5, dataset=ExpD_Dataloader(data=data), common_residues=set(topology),
                          peptide_trim=PEPTIDE_TRIM, centrality=False, check_trim=True, random_seed=42*k,
                          min_split_size=MIN_SPLIT_SIZE)
        with contextlib.redirect_stdout(io.StringIO()):
            tr, va = sp.sequence_cluster_stratified_split(n_clusters=N_CLUSTERS, peptide_disjoint=True)
        tr = sorted(int(d.top.fragment_index) for d in tr)
        va = sorted(int(d.top.fragment_index) for d in va)
        if sorted(tr+va) != list(range(len(data))):
            raise ValueError("stratified split is not a partition of the peptides")
        if tuple(tr) in seen:
            continue
        seen.add(tuple(tr))
        folds.append(dict(split=f"seqclu{N_CLUSTERS}_seed{sp.random_seed}", heldout="val: "+",".join(labels[i] for i in va),
                          seed_requested=42*k, seed_used=sp.random_seed, train_rows=tr, val_rows=va,
                          train=[labels[i] for i in tr], val=[labels[i] for i in va],
                          H=float(len(tr)/np.sum(1/sig[tr]**2)), cluster_strata=sp.last_cluster_strata))
        if len(folds) == N_STRAT_FOLDS:
            return folds
    raise ValueError(f"only {len(folds)} distinct stratified folds in 50 seeds")


def peptide_dataset(dexp, segs):
    """All 14 peptides as HDX_peptide datapoints, fragment_index = dexp column order."""
    import jaxent.src.interfaces.topology as pt
    from jaxent.src.custom_types.HDX import HDX_peptide
    data = []
    for i, (s, e) in enumerate(segs):
        top = pt.TopologyFactory.from_range(chain="A", start=int(s), end=int(e), fragment_index=i, peptide=True,
                                            peptide_trim=PEPTIDE_TRIM, fragment_name="MoPrPCrossVal")
        if sorted(top.peptide_residues) != list(range(s+PEPTIDE_TRIM, e+1)):
            raise ValueError(f"peptide_trim mismatch for {s}-{e}")
        data.append(HDX_peptide(dfrac=[float(v) for v in dexp[i]], top=top))
    return data


def prepare(out):
    import dataclasses
    from jaxent.src.custom_types.datapoint import ExpD_Datapoint
    from jaxent.src.custom_types.HDX import HDX_peptide
    from jaxent.src.models.HDX.BV.features import BV_input_features
    out.mkdir(parents=True, exist_ok=True)
    dexp, wts, segs, labels, times = source_data()
    sig = sigma_pep(wts)
    folds = block_folds(labels)
    delta, logp0s, meta = load_recipe_inputs()
    # --- datasplits (full + 6 block folds + stratified folds), fragment_index = dexp column
    ds = out/"datasplits"
    data = peptide_dataset(dexp, segs)
    save = lambda items, stem: ExpD_Datapoint.save_list_to_files(items, json_path=str(stem)+"_topology.json",
                                                                  csv_path=str(stem)+"_dfrac.csv")
    ds.mkdir(parents=True, exist_ok=True)
    save(data, ds/"full_dataset")
    strat = stratified_folds(data, labels, sig)
    layouts = {"blocks": folds, "sequence_cluster_stratified": [(f["split"], f["heldout"], f["train_rows"], f["val_rows"])
                                                                for f in strat]}
    for split_type, fl in layouts.items():
        for k, (split, held, tr, va) in enumerate(fl):
            sd = ds/split_type/f"split_{k:03d}"
            sd.mkdir(parents=True, exist_ok=True)
            save([data[i] for i in tr], sd/"train")
            save([data[i] for i in va], sd/"val")
    np.savez(ds/"precision_sigma_floor.npz", precision=np.diag(1.0/sig**2))
    write_json(ds/"folds.json", [dict(split_idx=k, split=s, heldout=h, train=[labels[i] for i in tr],
                                      val=[labels[i] for i in va], train_rows=tr, val_rows=va,
                                      H=float(len(tr)/np.sum(1/sig[tr]**2)))
                                 for k, (s, h, tr, va) in enumerate(folds)])
    write_json(ds/"sequence_cluster_stratified"/"folds.json", [dict(f, split_idx=k) for k, f in enumerate(strat)])
    for k, f in enumerate(strat):
        print(f"[prepare] stratified fold {k} (seed {f['seed_used']}): train {f['train']} | val {f['val']}", flush=True)
    # --- study cross-checks (read-only import of the selgci q0 code), when the artifacts are present
    Q = study_module()
    if Q is None:
        print(f"[prepare] study artifacts absent ({STUDY}); using the tracked inputs without cross-checks", flush=True)
    else:
        if [(a, b, list(c), list(d)) for a, b, c, d in Q.moprp_splits()] != [(a, b, list(c), list(d)) for a, b, c, d in folds]:
            raise ValueError("block folds differ from q0_common.moprp_splits")
        np.testing.assert_allclose(dexp, Q.D.DEXP, atol=0)
        np.testing.assert_allclose(times, Q.D.TIMES, rtol=1e-12)
        models = json.loads((STUDY/"pop"/"p1_models.json").read_text())
        for ens in ENSEMBLES:
            np.testing.assert_allclose(sig, Q.MoPrP(ens, floor=True).sig_pep, atol=0)
            if delta[ens] != float(models[f"{ens}|shift_clamp0|matched"]["delta"]):
                raise ValueError(f"tracked delta for {ens} differs from the study")
            if not np.array_equal(logp0s[ens], np.asarray(Q.moprp_p0(ens)[0], float)):
                raise ValueError(f"tracked log p0 for {ens} differs from the study")
        print("[prepare] tracked delta / p0 match the study artifacts", flush=True)
    infos = {}
    fdir = out/"features"
    fdir.mkdir(parents=True, exist_ok=True)
    (out/"p0").mkdir(parents=True, exist_ok=True)
    for ens in ENSEMBLES:
        feat = BV_input_features.load(str(FEATURES_SRC/f"features_{ens}.npz"))
        k = np.asarray(feat.k_ints, float)
        scaled = dataclasses.replace(feat, k_ints=np.asarray(k*np.exp(-delta[ens]), dtype=np.asarray(feat.k_ints).dtype))
        scaled.save(str(fdir/f"features_{ens}.npz"))
        (fdir/f"topology_{ens}.json").write_bytes((FEATURES_SRC/f"topology_{ens}.json").read_bytes())
        logp0 = logp0s[ens]
        if len(logp0) != np.asarray(feat.heavy_contacts).shape[-1]:
            raise ValueError(f"{ens}: p0 has {len(logp0)} frames, features {np.asarray(feat.heavy_contacts).shape[-1]}")
        np.savez(out/"p0"/f"logp0_{ens}.npz", logp0=logp0, p0=np.exp(logp0))
        lam, O, cons = load_p0_lagrangian(meta)[ens]
        if not np.allclose(lagrangian_logp0(lam, O), logp0, rtol=0, atol=1e-9):
            raise ValueError(f"{ens}: tracked p0 indicators/lambda do not reproduce log p0")
        np.savez(out/"p0"/f"lagrangian_{ens}.npz", potential=lam @ O, lam=lam, indicators=O,
                 constraints=np.array(cons), log_Z=float(np.max(lam @ O - logp0)) - np.log(O.shape[1]))
        h = np.asarray(feat.heavy_contacts, float); a = np.asarray(feat.acceptor_contacts, float)
        L0 = BC*h+BH*a
        ref = meta["ensembles"][ens]
        infos[ens] = dict(delta=delta[ens], frac_cells_clamped_in_study=float(np.mean(L0+delta[ens] < 0)),
                          **{key: ref[key] for key in ("p0_recovery", "p0_ESS", "uniform_recovery", "p0_constraints",
                                                       "p0_dropped", "p0_n_zero")})
        print(f"[prepare] {ens}: delta {delta[ens]:.4f}, clamped cells in study {infos[ens]['frac_cells_clamped_in_study']:.3f}, "
              f"p0 rec {infos[ens]['p0_recovery']:.1f} ESS {infos[ens]['p0_ESS']:.2f}, uniform rec "
              f"{infos[ens]['uniform_recovery']:.1f}", flush=True)
    write_p0_variants(out)
    priors = calibrated_priors(fdir)
    # --- sparse-map proline check on the copied features
    from jaxent.examples.common import loading
    from jaxent.src.data.splitting.sparse_map import check_unrepresented_residues
    names = loading.load_sequence_residue_names(str(SEQUENCE))
    missing = {}
    for ens in ENSEMBLES:
        _, topology = loading.load_features_and_topology(str(fdir), ens)
        full = HDX_peptide.load_list_from_files(json_path=str(ds/"full_dataset_topology.json"),
                                                csv_path=str(ds/"full_dataset_dfrac.csv"))
        miss = check_unrepresented_residues(topology, full, residue_names=names, allow_missing_residues=False)
        missing[ens] = {f"{full[i].top.residue_start}-{full[i].top.residue_end}": r for i, r in miss.items()}
    print(f"[prepare] peptide residues absent from features (must be prolines): {missing}", flush=True)
    return infos, missing, sig, priors


def write_p0_variants(out):
    """Hierarchical p0 variants (P0_VARIANTS) -> <out>/p0/<variant>/{logp0,lagrangian}_<ens>.npz; checks that the
    tracked indicators and multipliers reproduce the tracked log p0."""
    meta = json.loads((P0_HIERARCHY/"p0_hierarchy.json").read_text())
    for v in P0_VARIANTS:
        d = out/"p0"/v
        d.mkdir(parents=True, exist_ok=True)
        for ens in ENSEMBLES:
            logp0 = np.loadtxt(P0_HIERARCHY/v/f"logp0_{ens}.txt", dtype=float)
            O = np.atleast_2d(np.loadtxt(P0_HIERARCHY/v/f"indicators_{ens}.txt", dtype=float))
            m = meta["variants"][v][ens]
            lam = np.asarray(m["lam"], float)
            if not np.allclose(lagrangian_logp0(lam, O), logp0, rtol=0, atol=1e-9):
                raise ValueError(f"{v} {ens}: tracked indicators/lambda do not reproduce log p0")
            np.savez(d/f"logp0_{ens}.npz", logp0=logp0, p0=np.exp(logp0))
            np.savez(d/f"lagrangian_{ens}.npz", potential=lam @ O, lam=lam, indicators=O,
                     constraints=np.array(m["constraints"]))
            print(f"[prepare] p0 {v} {ens}: constraints {m['constraints']}, p0 recovery "
                  f"{m['p0_recovery_state_target']:.1f} (cumulative target {m['p0_recovery_cumulative_target']:.1f})",
                  flush=True)


def calibrated_priors(fdir):
    """Median-calibrated BV priors (see CAL_ARMS) -> <out>/bv_priors.json and per-prior feature copies
    features/cal-<source>-<approach>-<mode>/features_<ens>.npz with k_int * exp(-delta)."""
    import dataclasses
    from jaxent.src.analysis.bv_calibration import calibrate_bv_median
    from jaxent.src.models.HDX.BV.features import BV_input_features
    pfact = dict(np.loadtxt(DATA/"median.pfact"))
    times = np.asarray(configured_model().params.timepoints, float).reshape(-1)
    residues = lambda d, e: [t["residues"] for t in json.loads((d/f"topology_{e}.json").read_text())["topologies"]]
    single = BV_input_features.load(str(SINGLE_FEATURES/"features_AF2_MSAss.npz"))
    if np.asarray(single.heavy_contacts).shape[1] != 1:
        raise ValueError("single-structure features must have one frame")
    priors = {f"cal-{src}-{ap}": {} for src in CAL_SOURCES for ap in CAL_APPROACHES}
    for ens in ENSEMBLES:
        if residues(SINGLE_FEATURES, "AF2_MSAss") != residues(FEATURES_SRC, ens):
            raise ValueError(f"single-structure residues differ from {ens}")
        if not np.allclose(np.asarray(single.k_ints), np.asarray(BV_input_features.load(
                str(FEATURES_SRC/f"features_{ens}.npz")).k_ints)):
            raise ValueError(f"single-structure k_int differ from {ens}")
        feat = BV_input_features.load(str(FEATURES_SRC/f"features_{ens}.npz"))
        res = [r[0] for r in residues(FEATURES_SRC, ens)]
        y = np.array([pfact.get(int(r), -1.0) for r in res])
        for ap in CAL_APPROACHES:
            for mode in CAL_MODES.values():
                for src, f, m in (("single", single, "rate"), ("ens", feat, mode)):   # one frame: rate is exact
                    c = calibrate_bv_median(f.heavy_contacts, f.acceptor_contacts, y, y > 0, None, m, ap,
                                            k_ints=f.k_ints, timepoints=times, bv_bc=BC, bv_bh=BH)
                    priors[f"cal-{src}-{ap}"].setdefault(ens, {})[mode] = dict(
                        s=c.s, delta=c.delta, bv_bc=c.bv_bc, bv_bh=c.bv_bh, calibrated_mode=m,
                        target_median=c.target_median, model_median=c.model_median,
                        uncalibrated_median=c.uncalibrated_median, n_residues=c.n_residues, n_at_bound=c.n_at_bound)
                    d = fdir/f"cal-{src}-{ap}-{mode}"
                    d.mkdir(parents=True, exist_ok=True)
                    k = np.asarray(feat.k_ints, float)
                    dataclasses.replace(feat, k_ints=np.asarray(k*np.exp(-c.delta), dtype=np.asarray(feat.k_ints).dtype)
                                        ).save(str(d/f"features_{ens}.npz"))
                    (d/f"topology_{ens}.json").write_bytes((FEATURES_SRC/f"topology_{ens}.json").read_bytes())
                    print(f"[prepare] {ens} cal-{src}-{ap}-{mode}: s {c.s:.4f} delta {c.delta:+.4f} "
                          f"(bc {c.bv_bc:.4f}, bh {c.bv_bh:.4f})", flush=True)
    out = dict(description="median-calibrated BV priors (jaxent.src.analysis.bv_calibration.calibrate_bv_median); "
                           "residues median.pfact > 0; ens = uniform weights, mode's own effective ln PF; single = "
                           "MoPrP_max_plddt_4334.pdb (one frame)", single_features=str(SINGLE_FEATURES),
               bv_default=[BC, BH], priors=priors)
    write_json(fdir.parent/"bv_priors.json", out)
    return priors


# ============================================================================ fit
def configured_model(frame_averaging_mode="rate"):
    from jaxent.examples.common import loading
    from jaxent.examples.common.uptake_models import build_uptake_model
    from jaxent.src.custom_types.key import m_key
    times = loading.load_hdx_timepoints_minutes(DATA/"moprp.times")
    model = build_uptake_model("standard", times, kint_unit="min^-1")
    model.forward[m_key("HDX_peptide")].frame_averaging_mode = frame_averaging_mode
    p = model.params
    if not (np.isclose(np.asarray(p.bv_bc).item(), BC) and np.isclose(np.asarray(p.bv_bh).item(), BH)):
        raise ValueError("BV defaults are not 0.35 / 2.0")
    return model


def context(spec):
    from jaxent.examples.common import loading
    with contextlib.redirect_stdout(io.StringIO()):
        features, topology = loading.load_features_and_topology(str(spec.features_dir), spec.ensemble)
        train, val, full, _ = loading.load_experimental_data("", str(spec.datasplit_dir), spec.split_type,
                                                             spec.split_idx)
    model = configured_model(spec.frame_averaging_mode)
    bc, bh, _ = spec.bv_prior
    if (bc, bh) != (BC, BH):
        import dataclasses
        import jax.numpy as jnp
        p = model.params
        model.params = dataclasses.replace(p, bv_bc=jnp.asarray([bc], dtype=jnp.asarray(p.bv_bc).dtype),
                                           bv_bh=jnp.asarray([bh], dtype=jnp.asarray(p.bv_bh).dtype))
    drop = set(excluded_rows(spec.arm))
    if drop:
        train = [d for d in train if int(d.top.fragment_index) not in drop]
        val = [d for d in val if int(d.top.fragment_index) not in drop]
    for d in (train, val, full):
        loading.validate_hdx_timepoint_count(d, np.asarray(model.params.timepoints), label=spec.ensemble)
    return features, topology, model, train, val, full


def soft_level_restraint(spec, train_rows):
    """Packed target of level_logit_gaussian_loss for a soft-level arm, and its slot weight (see SOFT_ARMS)."""
    z = np.load(spec.lagrangian_path)
    O, names = np.atleast_2d(np.asarray(z["indicators"], float)), [str(c) for c in z["constraints"]]
    meta = json.loads((P0_HIERARCHY/"p0_hierarchy.json").read_text())
    targets = dict(zip(meta["level_names"], meta["level_targets"]))
    keep = [k for k, n in enumerate(names) if n in LEVEL_DG_SIGMA]
    levels = [names[k] for k in keep]
    t = np.array([targets[n] for n in levels])
    sig_dG = np.array([LEVEL_DG_SIGMA[n] for n in levels])
    logit_t = np.log(t)-np.log1p(-t)
    packed = np.concatenate([O[keep], logit_t[:, None], (sig_dG/RT_KCAL)[:, None]], axis=1)
    dexp, wts, *_ = source_data()
    weight = 1.0/(dexp.shape[1]*np.sum(1.0/sigma_pep(wts)[list(train_rows)]**2))
    return dict(packed=packed, weight=float(weight), levels=levels, targets=t.tolist(),
                dG_target=(-RT_KCAL*logit_t).tolist(), sigma_dG=sig_dG.tolist(), RT=RT_KCAL)


def p0_shells(indicators, logp0):
    """Shells of nested 0/1 level indicators: {ids (n_frames,), patterns (n_shells, n_levels), masses (p0 mass)}.

    Requires the indicators to be nested (each frame's pattern is 1 for its first j levels), so that the shells number
    n_levels + 1 and fixing their masses is equivalent to holding every <O_s>_w at its p0 value.
    """
    O = np.atleast_2d(np.asarray(indicators, float))
    if not np.all((O == 0) | (O == 1)) or np.any(np.diff(O, axis=0) > 0):
        raise ValueError("p0 indicators must be nested 0/1 levels (deeper level open => shallower open)")
    patterns, ids = np.unique(O.T, axis=0, return_inverse=True)
    ids = np.asarray(ids).reshape(-1)
    if len(patterns) != O.shape[0]+1:
        raise ValueError(f"expected {O.shape[0]+1} shells, found {len(patterns)}")
    p0 = np.exp(np.asarray(logp0, float) - np.max(logp0)); p0 /= p0.sum()
    masses = np.bincount(ids, weights=p0, minlength=len(patterns))
    if not np.allclose(O @ p0, [masses[patterns[:, k] == 1].sum() for k in range(O.shape[0])], atol=1e-12):
        raise ValueError("shell masses do not reproduce the level expectations")
    return dict(ids=ids.astype(np.int64), patterns=patterns, masses=masses)


def run_fit(spec):
    import jax.numpy as jnp
    from jaxent.examples.common import loading
    from jaxent.examples.common.config import LossConfig, OptimizationConfig
    from jaxent.examples.common.losses import maxent_reverse_KL_lagrangian_loss, maxent_reverse_KL_logp0_loss
    from jaxent.examples.common.optimization import create_data_loaders, run_optimization
    from jaxent.src.custom_types.key import m_key
    features, topology, model, train, val, _ = context(spec)
    settings = arm_settings(spec.arm)
    if settings["frame_averaging_mode"] != spec.frame_averaging_mode:
        raise ValueError(f"{spec.run_id}: spec averaging mode does not match arm {spec.arm}")
    template = json.loads(TEMPLATE.read_text())
    if template["loss_config"]["optimize_bv_params"]:
        raise ValueError("template must have fixed BV parameters")
    options = OptimizationConfig(**{**template["opt_config"], "n_steps": spec.n_steps,
                                    "covariance_matrix_path": str(spec.precision_path),
                                    "inner_step_size": settings["inner_step_size"]})
    bv = dict(optimize_bv_params=False)
    if settings["bv_trainable"]:
        bv = dict(optimize_bv_params=True, trainable_model_parameters=frozenset({"bv_bc", "bv_bh"}))
        if settings["bv_reg"]:
            bv.update(regularization_losses=[{"name": f"model_params_{settings['bv_reg']}_loss"}],
                      bv_reg_scaling=settings["bv_lambda"])
    loss = LossConfig(primary_loss="hdx_uptake_sigma_MSE_loss", maxent_scaling=spec.maxent_scaling, **bv)
    extra = {}
    logp0 = np.asarray(np.load(spec.p0_path)["logp0"], dtype=np.float64)
    if settings["regulariser"] == "p0":
        extra["frame_regularizer"] = ("maxent_reverse_KL_logp0_loss", maxent_reverse_KL_logp0_loss,
                                      jnp.asarray(logp0, dtype=jnp.float32), 1.0/spec.maxent_scaling)
    elif settings["regulariser"] == "uniform":
        extra["frame_regularizer"] = ("maxent_reverse_KL_logp0_loss (uniform)", maxent_reverse_KL_logp0_loss,
                                      jnp.full(len(logp0), -np.log(len(logp0)), dtype=jnp.float32),
                                      1.0/spec.maxent_scaling)
    elif settings["regulariser"] == "lagrangian":
        phi = np.asarray(np.load(spec.lagrangian_path)["potential"], dtype=np.float64)   # float64 lambda.O
        extra["frame_regularizer"] = ("maxent_reverse_KL_lagrangian_loss", maxent_reverse_KL_lagrangian_loss,
                                      jnp.asarray(phi, dtype=jnp.float32), 1.0/spec.maxent_scaling)
    shells = None
    if settings["fixed_shells"]:
        if settings["start"] != "p0" or settings["regulariser"] != "p0":
            raise ValueError(f"{spec.arm}: fixed shells need regulariser p0 and start p0")
        shells = p0_shells(np.load(spec.lagrangian_path)["indicators"], logp0)
        extra.update(frame_group_ids=shells["ids"], frame_group_masses=shells["masses"])
    soft = None
    if settings["soft_levels"]:
        from jaxent.examples.common.losses import level_logit_gaussian_loss
        soft = soft_level_restraint(spec, [int(d.top.fragment_index) for d in train])
        extra["extra_frame_losses"] = [("level_logit_gaussian_loss", level_logit_gaussian_loss,
                                        jnp.asarray(soft["packed"], dtype=jnp.float32), soft["weight"])]
    if settings["start"] == "p0":
        p0 = np.exp(logp0 - np.max(logp0)); p0 /= p0.sum()
        extra["initial_frame_weights"] = jnp.asarray(p0, dtype=jnp.float32)/jnp.sum(jnp.asarray(p0, dtype=jnp.float32))
    names = loading.load_sequence_residue_names(str(SEQUENCE))
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        loader = create_data_loaders(train+val, train, val, features, topology,
                                     normalize_sparse_map_rows=True, residue_names=names)
        run_optimization(train_data=train, val_data=val, prior_data=loader, features=features, feature_top=topology,
                         forward_model=model, model_parameters=model.params, convergence=options.convergence_rates,
                         loss_config=loss, opt_config=options, name=spec.run_id, output_dir=str(spec.run_dir),
                         execution_mode="compiled", normalize_sparse_map_rows=True, residue_names=names, **extra)
    config = json.loads(spec.config_path.read_text())
    config["effective_settings"]["frame_averaging_mode"] = model.forward[m_key("HDX_peptide")].frame_averaging_mode
    config["moprp_recipe"] = dict(spec=asdict(spec), training_loss="hdx_uptake_sigma_MSE_loss (diag per-peptide "
                                  "precision 1/sigma_p^2, trace-normalised by the loader)", kint_unit="min^-1",
                                  time_unit="min", bv_initial=list(spec.bv_prior), regulariser_weight=1/spec.maxent_scaling,
                                  regulariser={"p0": "KL(w||p0_dG) maxent_reverse_KL_logp0_loss",
                                               "uniform": "KL(w||uniform) maxent_reverse_KL_logp0_loss",
                                               "lagrangian": "KL(w||uniform) - lambda.<O>_w (p0 multipliers fixed) "
                                                             "maxent_reverse_KL_lagrangian_loss",
                                               "convexKL_uniform": "maxent_convexKL_loss KL(uniform||w)"}
                                  [settings["regulariser"]] + f", start {settings['start']}"
                                  + (", shell masses fixed at p0 (level constraints exact)" if shells else "")
                                  + (", + soft level restraint (measured dG +- sigma)" if soft else ""),
                                  fixed_shells=None if shells is None else dict(
                                      masses=shells["masses"].tolist(), patterns=shells["patterns"].tolist(),
                                      n_frames=np.bincount(shells["ids"]).tolist()),
                                  soft_levels=None if soft is None else {k: v for k, v in soft.items() if k != "packed"},
                                  inner_adam_step=settings["inner_step_size"], arm_settings=settings,
                                  fit_seconds=time.time()-t0, code_sha256=digest(Path(__file__)))
    write_json(spec.config_path, config)
    print(f"Completed {spec.run_id} in {time.time()-t0:.0f}s", flush=True)


def completed(spec):
    if not spec.history_path.exists() or not spec.config_path.exists():
        return False
    try:
        stored = json.loads(spec.config_path.read_text()).get("moprp_recipe", {}).get("spec")
        return stored is not None and RunSpec(**stored) == spec
    except (OSError, ValueError, TypeError):
        return False


def execute(specs, args):
    pending = [s for s in specs if not completed(s)]
    cores = sorted(os.sched_getaffinity(0))
    if args.cores:
        cores = [int(c) for c in args.cores.split(",")]
    for name in ("logs", "specs"):
        (args.output_dir/name).mkdir(exist_ok=True)

    def queue(slot):
        failures = []
        for spec in pending[slot::args.jobs]:
            path = args.output_dir/"specs"/f"{spec.run_id}.json"
            write_json(path, asdict(spec))
            with (args.output_dir/"logs"/f"{spec.run_id}.log").open("w") as log:
                cmd = ["taskset", "-c", ",".join(map(str, cores[2*slot:2*slot+2])), sys.executable,
                       str(Path(__file__).resolve()), "--worker-spec", str(path)]
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2"}).returncode
            print(f"Fit {spec.run_id}: exit {code}", flush=True)
            if code:
                failures.append(spec.run_id)
        return failures
    print(f"Fitting {len(pending)} of {len(specs)} runs with {args.jobs} jobs", flush=True)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failures = [n for g in pool.map(queue, range(args.jobs)) for n in g]
    print(f"Fit phase wall time {time.time()-t0:.0f}s", flush=True)
    if failures:
        raise RuntimeError(f"failed fits: {failures}")


def conv_check_subset():
    """20000-step convergence check: S indices near ESS ~90/50/20 % per arm (fixed after the 5000-step pass)."""
    return {("kl_dg_p0", 20), ("kl_dg_p0", 25), ("kl_dg_p0", 28),
            ("maxent_uniform", 19), ("maxent_uniform", 21), ("maxent_uniform", 22)}


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("prepare", "fit", "export-inputs"), default="prepare")
    ap.add_argument("--split-type", choices=SPLIT_TYPES, default="blocks")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cores", help="explicit comma-separated CPU list (2 per job)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--ensembles", default=",".join(ENSEMBLES))
    ap.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated; available: {','.join(ALL_ARMS)}")
    ap.add_argument("--splits", default=None, help="comma-separated fold indices (default: all folds)")
    ap.add_argument("--conv-check", action="store_true", help=f"{CONV_CHECK_STEPS}-step runs on split 0, 3 S per arm")
    ap.add_argument("--limit", type=int, help="fit only the first N pending specs (timing tests)")
    ap.add_argument("--worker-spec", type=Path)
    args = ap.parse_args()
    if args.worker_spec:
        spec = RunSpec(**json.loads(args.worker_spec.read_text()))
        if not completed(spec):
            run_fit(spec)
        return
    if args.phase == "export-inputs":
        export_inputs()
        return
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mpath = args.output_dir/"manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    if args.phase == "prepare":
        infos, missing, sig, priors = prepare(args.output_dir)
        inputs = [DATA/n for n in ("moprp.dexp", "moprp.weights", "moprp.times", "moprp.seq")]
        inputs += [DATA/"_output"/"MoPrP_segments.txt", TEMPLATE, RECIPE_INPUTS/"recipe_inputs.json"]
        inputs += [RECIPE_INPUTS/f"logp0_{e}.txt" for e in ENSEMBLES]
        inputs += [P0_HIERARCHY/"p0_hierarchy.json"] + [P0_HIERARCHY/v/f"{k}_{e}.txt" for v in P0_VARIANTS
                                                        for k in ("logp0", "indicators") for e in ENSEMBLES]
        inputs += [FEATURES_SRC/f"{p}_{e}.{x}" for e in ENSEMBLES for p, x in (("features", "npz"), ("topology", "json"))]
        inputs += [SINGLE_FEATURES/"features_AF2_MSAss.npz", SINGLE_FEATURES/"topology_AF2_MSAss.json"]
        manifest.update(created_utc=datetime.now(timezone.utc).isoformat(), git=git_head(),
                        optimization_code_sha256=fitting_code_sha256(), input_sha256={str(p): digest(p) for p in inputs},
                        ensembles=infos, sparse_map_missing_residues=missing, sigma_pep=sig.tolist(), bv_priors=priors,
                        settings=dict(S_grid=S_GRID, arms=list(ARMS), split_types=list(SPLIT_TYPES),
                                      folds=dict(blocks="q0_common.moprp_splits",
                                                 sequence_cluster_stratified=f"k={N_CLUSTERS}, peptide_disjoint, "
                                                 f"{N_STRAT_FOLDS} distinct folds, min_split_size {MIN_SPLIT_SIZE}"),
                                      arm_inner_step_size=ARM_INNER_STEP,
                                      bv_fixed=dict(bc=BC, bh=BH), frame_averaging_mode="rate", peptide_trim=PEPTIDE_TRIM,
                                      normalize_sparse_map_rows=True, primary_loss="hdx_uptake_sigma_MSE_loss",
                                      sigma="per-peptide pooled RMS of 1/weights, floor 0.0586",
                                      delta="k_int * exp(-delta) (no lnPF floor)", template_opt_config=str(TEMPLATE),
                                      strength_mapping="maxent_scaling S_p = 2 S / H, H = n_train / sum_train 1/sigma^2"))
        write_json(mpath, manifest)
        return
    if not manifest:
        ap.error("run --phase prepare first")
    if manifest["optimization_code_sha256"] != fitting_code_sha256():
        changed = [k for k, v in fitting_code_sha256().items() if manifest["optimization_code_sha256"].get(k) != v]
        print(f"WARNING: fitting code changed since prepare: {changed}", flush=True)
    if args.conv_check:
        specs = build_specs(args.output_dir, ensembles=args.ensembles.split(","), arms=args.arms.split(","),
                            splits=(0,), n_steps=CONV_CHECK_STEPS, s_subset=conv_check_subset(),
                            split_type=args.split_type)
    else:
        specs = build_specs(args.output_dir, ensembles=args.ensembles.split(","), arms=args.arms.split(","),
                            splits=None if args.splits is None else [int(x) for x in args.splits.split(",")],
                            split_type=args.split_type)
    if args.limit:
        specs = [s for s in specs if not completed(s)][:args.limit]
    manifest.setdefault("fit_phases", []).append(dict(utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                                                      git=git_head(), n_specs=len(specs)))
    key = "conv_check_specs" if args.conv_check else "specs"
    known = {s["run_id"]: s for s in manifest.get(key, [])}
    known.update({s.run_id: dict(asdict(s), run_id=s.run_id) for s in specs})
    manifest[key] = sorted(known.values(), key=lambda s: s["run_id"])
    write_json(mpath, manifest)
    t0 = time.time()
    execute(specs, args)
    manifest = json.loads(mpath.read_text())
    manifest.setdefault("fit_wall_seconds", []).append(dict(conv_check=args.conv_check, n=len(specs),
                                                            seconds=time.time()-t0, jobs=args.jobs))
    write_json(mpath, manifest)


if __name__ == "__main__":
    main()
