#!/usr/bin/env python3
"""TeaA ISO control for the reweighting recipe, through the first-party jaxent pipeline.

The recipe (as used for MoPrP and aSyn): sigma-weighted MSE fit with BV fixed, reverse KL(w || uniform) / S frame
regulariser, inner Adam step 0.1, final states + prior as candidates, rule D (GCI with the measured sigma) selection.
Here the answer is known: a self-consistent target (data/generate_iso_targets.py, frame_uptake, BV 0.35 / 2.0,
40 % open / 60 % closed) with i.i.d. Gaussian noise, so recovery % tests the whole recipe.

Inputs (fitting/jaxENT/_self_consistent_iso/):
  * target_frame_uptake/residue_noise<sigma>_seed<k>/  noisy residue targets (generate_iso_targets.py --add-noise-to;
    identical to the selgci study's noisy targets), one sigma for every cell
  * datasplits_seqclu3/sequence_cluster_stratified/split_00k/  cluster-stratified splits (splitdata_ISO.py
    --split-types sequence_cluster_stratified --n-clusters 3) made on the noiseless target; the same residue
    membership is used for every noise realisation
  * fit_features/features_iso_{bi,tri}.npz  ISO_BI (874 frames) / ISO_TRI (2225 frames), k_int min^-1

Fit (common.optimization.run_optimization, compiled): BV_model standard uptake forward, frame_averaging_mode
"frame_uptake" (the target's semantics), bc 0.35 / bh 2.0 fixed; hdx_uptake_sigma_MSE_loss with precision
diag(1/sigma^2) (trace-normalised by the loader); frame_regularizer maxent_reverse_KL_logp0_loss with uniform log p0,
start uniform; Adam, learning_rate 1.0 (gradient pre-scale), inner_step_size 0.1, 2000 steps, forward_model_scaling
1000, EMA 0.5 (the aSyn residue-PF campaign settings). Since 2026-12-26 the frame-weight step decays (cosine) from 0.1
to 1 % of it over the fit; earlier campaigns used a constant step.

Splits and S grid are fixed at --phase prepare (--splits-dir, --s-grid-n; stored in manifest.json settings and read
back by every later phase and by the selection script). Defaults reproduce recipe_seqclu3_20261114.
2026-12-02: recipe_seqclu3_pairs_20261202 = --splits-dir datasplits_seqclu3_pairs/sequence_cluster_stratified
(splitdata_ISO.py --strata pairs) --s-grid-n 41.
2026-12-03: --layout (prepare; stored in settings, default residue) picks the target layout, e.g. pepsin = the 106
overlapping pepsin peptides (target_frame_uptake/pepsin_noise<sigma>_seed<k>/, same sigma per cell and seeds).
recipe_seqclu3_pairs_pepsin_20261203 = --layout pepsin --splits-dir
datasplits_seqclu3_pairs_pepsin_groups/sequence_cluster_stratified (splitdata_ISO.py --strata pairs --overlap-groups:
whole overlap-connected peptide groups, train and val share no residue) --s-grid-n 41 --normalize-sparse-map-rows.
--normalize-sparse-map-rows (prepare; stored in settings, default off): the peptide map is the mean over the peptide's
trimmed residues present in the features, as the targets are built (generate_iso_targets.aggregate_segment_map); the
legacy map divides by every trimmed residue, so the 30/106 pepsin peptides with a proline would be under-predicted.
No effect on the residue layout (every row is one represented residue).
2026-12-05: --prior-from <campaign> [--prior-rule ruleD_gci] (prepare): a second reweighting round. p0 per
(ensemble, sigma) = the arithmetic mean of that campaign's picked final-state weights over its 9 replicates
(3 noise seeds x 3 splits; written to <out>/priors/, settings.prior); every fit starts at p0 and is regularised by
KL(w || p0) / S. The pooled picks were fitted on every split's training residues, so round-2 held-out scores are not
independent of the data (accepted and labelled, user decision 2026-12-05).

Strength: runs are indexed by the study scale S of  chi2/cell + KL / S.  The pipeline minimises
1000/(1 + S_p) [S_p L + KL] with L = 1/2 H chi2/cell, H = n / sum 1/sigma^2 (the trace normalisation), so
S_p = 2 S / H (run_moprp_recipe_sidecars.py derivation); with one sigma, H = sigma^2.

  python jaxent/examples/1_IsoValidation_OMass/fitting/jaxENT/run_iso_recipe.py --phase prepare
  python .../run_iso_recipe.py --phase fit --jobs 10
Selection: jaxent/examples/1_IsoValidation_OMass/analysis/select_iso_recipe.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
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

from jaxent.examples.common.provenance import provenance

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1]
REPO = EXAMPLE.parents[2]
SC = HERE / "_self_consistent_iso"
TARGET = SC / "target_frame_uptake"
SPLITS_SRC = SC / "datasplits_seqclu3" / "sequence_cluster_stratified"
FEATURES = SC / "fit_features"
DEFAULT_OUTPUT = SC / "recipe_seqclu3_20261114"
SPLIT_TYPE = "sequence_cluster_stratified"
ENSEMBLES = ("iso_bi", "iso_tri")
SIGMAS = (0.01, 0.02)
SEEDS = (0, 1, 2)
N_SPLITS = 3
S_RANGE = (-2.5, 2.5)   # log10 S
LAYOUTS = ("residue", "pepsin")


def make_s_grid(n):
    return tuple(float(x) for x in np.logspace(*S_RANGE, n))


S_GRID = make_s_grid(21)
TIMEPOINTS = (0.167, 1.0, 10.0, 60.0, 120.0)
BC, BH = 0.35, 2.0
N_STEPS = 2000
INNER_STEP = 0.1
FRAME_STEP_DECAY_FINAL = 0.01   # frame-weight Adam step: cosine decay to this fraction over the fit (2026-12-26)
OPT = dict(learning_rate=1.0, optimizer="adam", ema_alpha=0.5, forward_model_scaling=1000.0, step_chunk_size=100,
           lr_adjustment=True, convergence_rates=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8], tolerance=1e-10)


def noise_tag(sigma, seed, layout="residue"):
    return f"{layout}_noise{sigma:g}_seed{seed}"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def git_head():
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip())
        return dict(head=head, dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(head="unknown", dirty=None)


def fitting_code_sha256():
    paths = list((REPO / "jaxent/src").rglob("*.py"))
    common = REPO / "jaxent/examples/common"
    paths += [common / n for n in ("optimization.py", "config.py", "loading.py", "losses.py", "uptake_models.py")]
    paths += [Path(__file__)]
    return {str(p.relative_to(REPO)): digest(p) for p in sorted(set(paths))}


def strength_for(S, sigma):
    """pipeline maxent_scaling S_p for study scale S (S_p = 2 S / H, H = sigma^2 for one sigma)."""
    return 2.0 * S / sigma ** 2


# ============================================================================ specs
@dataclass(frozen=True)
class RunSpec:
    ensemble: str
    sigma: float
    seed: int
    split_idx: int
    s_index: int
    S: float                # study scale (chi2/cell + KL/S)
    maxent_scaling: float   # pipeline S_p (KL weight 1/S_p)
    n_steps: int
    output_dir: str
    inner_step_size: float = INNER_STEP
    frame_averaging_mode: str = "frame_uptake"
    layout: str = "residue"   # target layout (2026-12-03); specs stored before then are residue
    normalize_sparse_map_rows: bool = False   # peptide map = mean over represented residues (2026-12-03)
    prior_path: str = ""      # frame prior p0 (.npy, start + KL reference); "" = uniform (2026-12-05)

    @property
    def run_id(self):
        return (f"ISO_{self.ensemble[4:].upper()}_sigMSE_s{self.sigma:g}_seed{self.seed}_{SPLIT_TYPE}"
                f"_split{self.split_idx:03d}_S{self.s_index:02d}_{self.S:.4g}")

    @property
    def run_dir(self):
        return (Path(self.output_dir) / "runs" / self.ensemble / noise_tag(self.sigma, self.seed, self.layout)
                / f"split{self.split_idx:03d}" / self.run_id)

    @property
    def history_path(self):
        return self.run_dir / f"{self.run_id}_results.hdf5"

    @property
    def config_path(self):
        return self.run_dir / f"{self.run_id}_config.json"

    @property
    def datasplit_dir(self):
        return Path(self.output_dir) / "datasplits" / noise_tag(self.sigma, self.seed, self.layout)

    @property
    def precision_path(self):
        return self.datasplit_dir / "precision.npz"


def campaign_s_grid(output_dir):
    """The S grid fixed at --phase prepare (manifest settings); S_GRID for campaigns without a manifest."""
    mpath = Path(output_dir) / "manifest.json"
    if mpath.exists():
        grid = json.loads(mpath.read_text()).get("settings", {}).get("S_grid")
        if grid:
            return tuple(float(x) for x in grid)
    return S_GRID


def campaign_setting(output_dir, name, default):
    """A setting fixed at --phase prepare (manifest settings); default for campaigns made before it existed."""
    mpath = Path(output_dir) / "manifest.json"
    if mpath.exists():
        return json.loads(mpath.read_text()).get("settings", {}).get(name, default)
    return default


def campaign_layout(output_dir):
    """The target layout fixed at --phase prepare; residue for campaigns before 2026-12-03."""
    return campaign_setting(output_dir, "layout", "residue")


def prior_file(output_dir, ensemble, sigma):
    return Path(output_dir) / "priors" / f"p0_{ensemble}_sigma{sigma:g}.npy"


def load_prior(spec_or_path, n_frames):
    """p0 of a spec (or a .npy path; "" = uniform), validated as a strictly positive simplex of n_frames."""
    path = getattr(spec_or_path, "prior_path", spec_or_path)
    if not path:
        return np.full(n_frames, 1.0 / n_frames)
    p0 = np.load(path).astype(float)
    if p0.shape != (n_frames,) or np.any(p0 <= 0) or not np.isclose(p0.sum(), 1.0):
        raise ValueError(f"{path}: not a strictly positive simplex of {n_frames} frames")
    return p0 / p0.sum()


def build_pooled_priors(source_dir, rule, out):
    """p0 per (ensemble, sigma) = mean over replicates of the picked weights of `rule` in source_dir/_selection."""
    import pandas as pd
    from jaxent.src.analysis.frame_weights import validated_frame_weight_simplex
    from jaxent.src.utils.hdf import load_optimization_history_from_file
    source_dir = Path(source_dir).resolve()
    picks = pd.read_csv(source_dir / "_selection" / "picks.csv")
    picks = picks[picks.rule == rule]
    if picks.empty:
        raise ValueError(f"{source_dir}: no {rule} picks")
    specs = [s for s in build_specs(source_dir) if completed(s)]
    info = {}
    for (ens, sigma), g in picks.groupby(["ensemble", "sigma"]):
        ws, members = [], []
        for r in g.itertuples():
            if r.kind == "prior":   # the uniform prior was picked (S = 0): filled in below
                hit, w = None, None
            else:
                hit = [s for s in specs if (s.ensemble, s.seed, s.split_idx) == (ens, int(r.seed), int(r.split))
                       and np.isclose(s.sigma, sigma) and np.isclose(s.S, r.S, rtol=1e-6)]
                if len(hit) != 1:
                    raise ValueError(f"{ens} sigma {sigma} seed {r.seed} split {r.split} S {r.S}: {len(hit)} runs")
                st = load_optimization_history_from_file(str(hit[0].history_path)).states[-1]
                w = np.asarray(validated_frame_weight_simplex(st.params.frame_weight_simplex), float)
                w = w / w.sum()
            ws.append(w)
            members.append(dict(seed=int(r.seed), split=int(r.split), S=float(r.S), kind=r.kind,
                                run=hit[0].run_id if hit else None))
        n_frames = {len(w) for w in ws if w is not None}
        if len(n_frames) != 1:
            raise ValueError(f"{ens} sigma {sigma}: weight vectors of different lengths")
        n_frames = n_frames.pop()
        ws = [np.full(n_frames, 1.0 / n_frames) if w is None else w for w in ws]   # prior picks: uniform
        if any(m["kind"] == "prior" for m in members) and specs and specs[0].prior_path:
            raise ValueError("prior picks of a campaign with a non-uniform prior are not supported")
        p0 = np.mean(ws, axis=0)
        p0 /= p0.sum()
        path = prior_file(out, ens, sigma)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, p0)
        info[f"{ens}_sigma{sigma:g}"] = dict(path=str(path), n_picks=len(ws), members=members,
                                             ESS=float(1.0 / np.sum(p0 ** 2) / n_frames), sha256=digest(path))
    return dict(source=str(source_dir), rule=rule, pooling="arithmetic mean of picked weights per (ensemble, sigma)",
                picks_sha256=digest(source_dir / "_selection" / "picks.csv"), priors=info)


def build_specs(output_dir, ensembles=ENSEMBLES, sigmas=SIGMAS, seeds=SEEDS, splits=range(N_SPLITS),
                s_indices=None, n_steps=N_STEPS, s_grid=None):
    specs = []
    s_grid = campaign_s_grid(output_dir) if s_grid is None else s_grid
    layout = campaign_layout(output_dir)
    normalize_rows = bool(campaign_setting(output_dir, "normalize_sparse_map_rows", False))
    has_prior = campaign_setting(output_dir, "prior", None) is not None
    for ens in ensembles:
        for sigma in sigmas:
            for seed in seeds:
                for k in splits:
                    for i, S in enumerate(s_grid):
                        if s_indices is not None and i not in s_indices:
                            continue
                        specs.append(RunSpec(ensemble=ens, sigma=sigma, seed=seed, split_idx=k, s_index=i, S=S,
                                             maxent_scaling=float(strength_for(S, sigma)), n_steps=n_steps,
                                             output_dir=str(output_dir), layout=layout,
                                             normalize_sparse_map_rows=normalize_rows,
                                             prior_path=str(prior_file(output_dir, ens, sigma)) if has_prior else ""))
    if len({s.run_id for s in specs}) != len(specs):
        raise ValueError("duplicate run ids")
    return specs


# ============================================================================ prepare
def prepare(out, splits_src=SPLITS_SRC, layout="residue"):
    import jaxent.src.interfaces.topology as pt
    from jaxent.src.custom_types.datapoint import ExpD_Datapoint
    from jaxent.src.custom_types.HDX import HDX_peptide

    segs = np.loadtxt(TARGET / layout / "target_segs.txt", dtype=int, ndmin=2)
    clean = np.loadtxt(TARGET / layout / "target_dfrac.dat")
    membership = {}
    for k in range(N_SPLITS):
        sd = splits_src / f"split_{k:03d}"
        membership[k] = {part: [t.fragment_index for t in pt.PTSerialiser.load_list_from_json(sd / f"{part}_topology.json")]
                         for part in ("train", "val")}
        if set(membership[k]["train"]) & set(membership[k]["val"]):
            raise ValueError(f"split {k}: train and val share fragments")
    info = {}
    for sigma in SIGMAS:
        for seed in SEEDS:
            tag = noise_tag(sigma, seed, layout)
            src = TARGET / tag
            y = np.loadtxt(src / "target_dfrac.dat")
            if not np.array_equal(np.loadtxt(src / "target_segs.txt", dtype=int, ndmin=2), segs):
                raise ValueError(f"{tag}: segments differ from the noiseless {layout} layout")
            data = [HDX_peptide(dfrac=[float(v) for v in y[i]],
                                top=pt.TopologyFactory.from_range(chain="A", start=int(s), end=int(e), fragment_index=i,
                                                                  peptide=True, peptide_trim=1, fragment_name="TeaISO"))
                    for i, (s, e) in enumerate(segs)]
            ds = out / "datasplits" / tag
            save = lambda items, stem: ExpD_Datapoint.save_list_to_files(
                items, json_path=str(stem) + "_topology.json", csv_path=str(stem) + "_dfrac.csv")
            ds.mkdir(parents=True, exist_ok=True)
            save(data, ds / "full_dataset")
            for k, m in membership.items():
                sd = ds / SPLIT_TYPE / f"split_{k:03d}"
                sd.mkdir(parents=True, exist_ok=True)
                save([data[i] for i in m["train"]], sd / "train")
                save([data[i] for i in m["val"]], sd / "val")
            np.savez(ds / "precision.npz", precision=np.eye(len(segs)) / sigma ** 2)
            info[tag] = dict(sigma=sigma, seed=seed, rms_noise=float(np.sqrt(np.mean((y - clean) ** 2))),
                             dfrac_sha256=digest(src / "target_dfrac.dat"))
    write_json(out / "datasplits" / "membership.json", membership)
    return info, membership


# ============================================================================ fit
def reference_residue_names():
    """resid -> resname of the target's reference PDB (TARGET/manifest.json source), for the sparse-map proline check."""
    import MDAnalysis as mda
    pdbs = [p for p in json.loads((TARGET / "manifest.json").read_text())["source"]["input_hashes"] if p.endswith(".pdb")]
    if len(pdbs) != 1:
        raise ValueError(f"expected one reference PDB in the target manifest, got {pdbs}")
    pdb = Path(pdbs[0])
    if not pdb.exists():   # manifest paths are absolute to the tree that built the target: re-root them here
        parts = pdb.parts
        if EXAMPLE.name not in parts:
            raise FileNotFoundError(pdb)
        pdb = EXAMPLE.joinpath(*parts[len(parts) - parts[::-1].index(EXAMPLE.name):])
    return {int(r.resid): str(r.resname) for r in mda.Universe(str(pdb)).select_atoms("protein").residues}


def configured_model():
    import jax.numpy as jnp
    from jaxent.examples.common.uptake_models import build_uptake_model
    from jaxent.src.custom_types.key import m_key
    model = build_uptake_model("standard", jnp.asarray(TIMEPOINTS), kint_unit="min^-1", time_unit="min")
    model.forward[m_key("HDX_peptide")].frame_averaging_mode = "frame_uptake"
    p = model.params
    if not (np.isclose(np.asarray(p.bv_bc).item(), BC) and np.isclose(np.asarray(p.bv_bh).item(), BH)):
        raise ValueError("BV defaults are not 0.35 / 2.0")
    return model


def run_fit(spec):
    import jax.numpy as jnp
    from jaxent.examples.common import loading
    from jaxent.examples.common.config import LossConfig, OptimizationConfig
    from jaxent.examples.common.losses import maxent_reverse_KL_logp0_loss
    from jaxent.examples.common.optimization import create_data_loaders, run_optimization
    with contextlib.redirect_stdout(io.StringIO()):
        features, topology = loading.load_features_and_topology(str(FEATURES), spec.ensemble)
        train, val, full, _ = loading.load_experimental_data("", str(spec.datasplit_dir), SPLIT_TYPE, spec.split_idx)
    model = configured_model()
    options = OptimizationConfig(**OPT, n_steps=spec.n_steps, inner_step_size=spec.inner_step_size,
                                 frame_step_decay_steps=spec.n_steps, frame_step_decay_final=FRAME_STEP_DECAY_FINAL,
                                 covariance_matrix_path=str(spec.precision_path))
    loss = LossConfig(primary_loss="hdx_uptake_sigma_MSE_loss", maxent_scaling=spec.maxent_scaling,
                      optimize_bv_params=False)
    n_frames = features.features_shape[-1]
    p0 = load_prior(spec, n_frames)
    log_p0 = jnp.asarray(np.log(p0), dtype=jnp.float32)
    init = None if not spec.prior_path else jnp.asarray(p0, dtype=jnp.float32)   # start at p0
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        names = reference_residue_names() if spec.normalize_sparse_map_rows else None
        loader = create_data_loaders(full, train, val, features, topology,
                                     normalize_sparse_map_rows=spec.normalize_sparse_map_rows, residue_names=names)
        run_optimization(train_data=train, val_data=val, prior_data=loader, features=features, feature_top=topology,
                         normalize_sparse_map_rows=spec.normalize_sparse_map_rows, residue_names=names,
                         initial_frame_weights=init,
                         forward_model=model, model_parameters=model.params, convergence=options.convergence_rates,
                         loss_config=loss, opt_config=options, name=spec.run_id, output_dir=str(spec.run_dir),
                         execution_mode="compiled",
                         frame_regularizer=("maxent_reverse_KL_logp0_loss", maxent_reverse_KL_logp0_loss, log_p0,
                                            1.0 / spec.maxent_scaling))
    config = json.loads(spec.config_path.read_text())
    config["iso_recipe"] = dict(spec=asdict(spec), training_loss="hdx_uptake_sigma_MSE_loss, precision diag(1/sigma^2)",
                                regulariser=("KL(w || uniform) maxent_reverse_KL_logp0_loss, start uniform"
                                             if not spec.prior_path else
                                             f"KL(w || p0) maxent_reverse_KL_logp0_loss, start p0 = {spec.prior_path}"),
                                bv_fixed=[BC, BH], fit_seconds=time.time() - t0, code_sha256=digest(Path(__file__)))
    write_json(spec.config_path, config)
    print(f"Completed {spec.run_id} in {time.time() - t0:.0f}s", flush=True)


def _relocatable(spec):
    """spec with output_dir and prior_path made relative to the campaign dir, so a campaign moved to another tree
    (e.g. unpacked from a bundle) still recognises its completed runs."""
    out = Path(spec.output_dir)
    prior = spec.prior_path
    if prior and Path(prior).is_relative_to(out):
        prior = str(Path(prior).relative_to(out))
    elif prior and Path(prior).parent.name == "priors" and Path(prior).parent.parent.name == out.name:
        prior = str(Path("priors") / Path(prior).name)   # absolute path of the same campaign in another tree
    return dataclasses.replace(spec, output_dir="", prior_path=prior)


def completed(spec):
    if not spec.history_path.exists() or not spec.config_path.exists():
        return False
    try:
        stored = json.loads(spec.config_path.read_text()).get("iso_recipe", {}).get("spec")
        return stored is not None and _relocatable(RunSpec(**stored)) == _relocatable(spec)
    except (OSError, ValueError, TypeError):
        return False


def execute(specs, args):
    pending = [s for s in specs if not completed(s)]
    cores = sorted(os.sched_getaffinity(0))
    for name in ("logs", "specs"):
        (args.output_dir / name).mkdir(exist_ok=True)

    def queue(slot):
        failures = []
        for spec in pending[slot::args.jobs]:
            path = args.output_dir / "specs" / f"{spec.run_id}.json"
            write_json(path, asdict(spec))
            with (args.output_dir / "logs" / f"{spec.run_id}.log").open("w") as log:
                cmd = ["taskset", "-c", ",".join(map(str, cores[2 * slot:2 * slot + 2])), sys.executable,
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
    print(f"Fit phase wall time {time.time() - t0:.0f}s", flush=True)
    if failures:
        raise RuntimeError(f"failed fits: {failures}")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("prepare", "fit"), default="prepare")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--ensembles", default=",".join(ENSEMBLES))
    ap.add_argument("--sigmas", default=",".join(f"{s:g}" for s in SIGMAS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--splits", default=",".join(map(str, range(N_SPLITS))))
    ap.add_argument("--s-indices", help="comma-separated S grid indices (default: all)")
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--worker-spec", type=Path)
    ap.add_argument("--splits-dir", type=Path, default=SPLITS_SRC,
                    help="prepare: dir with split_00k/{train,val}_topology.json (default: the seqclu3 alternating splits)")
    ap.add_argument("--layout", choices=LAYOUTS, default="residue",
                    help="prepare: target layout (target_frame_uptake/<layout>_noise<sigma>_seed<k>; default residue)")
    ap.add_argument("--normalize-sparse-map-rows", action="store_true",
                    help="prepare: peptide map = mean over represented residues (needed for peptide layouts)")
    ap.add_argument("--prior-from", type=Path,
                    help="prepare: campaign whose picks are pooled into p0 per (ensemble, sigma) (start + KL reference)")
    ap.add_argument("--prior-rule", default="ruleD_gci", help="prepare: the selection rule pooled (default ruleD_gci)")
    ap.add_argument("--s-grid-n", type=int, default=len(S_GRID),
                    help=f"prepare: number of log-spaced S values over 10^{S_RANGE[0]}..10^{S_RANGE[1]} (default 21)")
    args = ap.parse_args()
    if args.worker_spec:
        spec = RunSpec(**json.loads(args.worker_spec.read_text()))
        if not completed(spec):
            run_fit(spec)
        return
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mpath = args.output_dir / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    if args.phase == "prepare":
        splits_src = args.splits_dir.resolve()
        s_grid = make_s_grid(args.s_grid_n)
        if manifest.get("specs") and tuple(manifest["settings"]["S_grid"]) != s_grid:
            ap.error("this campaign already has fits on a different S grid")
        if manifest.get("specs") and manifest["settings"].get("layout", "residue") != args.layout:
            ap.error("this campaign already has fits on a different layout")
        if manifest.get("specs") and bool(manifest["settings"].get("normalize_sparse_map_rows", False)) != \
                args.normalize_sparse_map_rows:
            ap.error("this campaign already has fits with a different --normalize-sparse-map-rows")
        if manifest.get("specs") and (manifest["settings"].get("prior") is None) != (args.prior_from is None):
            ap.error("this campaign already has fits with a different prior")
        if manifest.get("specs") and args.prior_from is not None:
            ap.error("the priors of a campaign with fits are never rebuilt")
        prior = None if args.prior_from is None else build_pooled_priors(args.prior_from, args.prior_rule,
                                                                         args.output_dir)
        info, membership = prepare(args.output_dir, splits_src, args.layout)
        inputs = [TARGET / "manifest.json", TARGET / "noise_manifest.json", TARGET / args.layout / "target_dfrac.dat",
                  TARGET / args.layout / "target_segs.txt", TARGET / "target_frame_weights.npy",
                  TARGET / "target_state_labels.npy"]
        inputs += [splits_src / f"split_{k:03d}" / f"{p}_topology.json" for k in range(N_SPLITS) for p in ("train", "val")]
        inputs += [FEATURES / f"{p}_{e}.{x}" for e in ENSEMBLES for p, x in (("features", "npz"), ("topology", "json"))]
        manifest.update(created_utc=datetime.now(timezone.utc).isoformat(), git=git_head(), provenance=provenance(REPO),
                        optimization_code_sha256=fitting_code_sha256(), input_sha256={str(p): digest(p) for p in inputs},
                        noise=info, split_sizes={k: {p: len(v) for p, v in m.items()} for k, m in membership.items()},
                        settings=dict(S_grid=s_grid, splits_dir=str(splits_src), layout=args.layout,
                                      normalize_sparse_map_rows=args.normalize_sparse_map_rows, prior=prior, sigmas=SIGMAS, seeds=SEEDS, ensembles=ENSEMBLES,
                                      split_type=SPLIT_TYPE, n_clusters=3, bv_fixed=dict(bc=BC, bh=BH),
                                      frame_averaging_mode="frame_uptake", primary_loss="hdx_uptake_sigma_MSE_loss",
                                      regulariser=("maxent_reverse_KL_logp0_loss, uniform p0" if prior is None else
                                                   "maxent_reverse_KL_logp0_loss, pooled p0 (settings.prior), start p0"),
                                      opt=OPT,
                                      inner_step_size=INNER_STEP, n_steps=N_STEPS,
                                      frame_step_decay_final=FRAME_STEP_DECAY_FINAL,
                                      strength_mapping="maxent_scaling S_p = 2 S / sigma^2"))
        write_json(mpath, manifest)
        print(f"prepared {args.output_dir}: {json.dumps(manifest['split_sizes'])}")
        return
    if not manifest:
        ap.error("run --phase prepare first")
    if manifest["optimization_code_sha256"] != fitting_code_sha256():
        changed = [k for k, v in fitting_code_sha256().items() if manifest["optimization_code_sha256"].get(k) != v]
        print(f"WARNING: fitting code changed since prepare: {changed}", flush=True)
    specs = build_specs(args.output_dir, ensembles=args.ensembles.split(","),
                        sigmas=[float(s) for s in args.sigmas.split(",")], seeds=[int(s) for s in args.seeds.split(",")],
                        splits=[int(s) for s in args.splits.split(",")],
                        s_indices=None if not args.s_indices else {int(s) for s in args.s_indices.split(",")},
                        n_steps=args.n_steps)
    manifest.setdefault("fit_phases", []).append(dict(utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                                                      git=git_head(), provenance=provenance(REPO), n_specs=len(specs)))
    known = {s["run_id"]: s for s in manifest.get("specs", [])}
    known.update({s.run_id: dict(asdict(s), run_id=s.run_id) for s in specs})
    manifest["specs"] = sorted(known.values(), key=lambda s: s["run_id"])
    write_json(mpath, manifest)
    t0 = time.time()
    execute(specs, args)
    manifest = json.loads(mpath.read_text())
    manifest.setdefault("fit_wall_seconds", []).append(dict(n=len(specs), seconds=time.time() - t0, jobs=args.jobs))
    write_json(mpath, manifest)


if __name__ == "__main__":
    main()
