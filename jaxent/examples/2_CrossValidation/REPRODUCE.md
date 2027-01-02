# Reproducing the MoPrP results (uptake and opening restraints)

This example fits the MoPrP HDX-MS uptake (14 peptides x 15 timepoints) with maximum-entropy reweighting of two AF2
pools (AF2_MSAss, AF2_filtered; 500 clustered representatives each), with and without a soft restraint on the
opening free energies of the PUF levels, and compares the recovered Folded/PUF1/PUF2 populations (97.1 / 2.4 / 0.5 %)
with the target. `e2e.sh` runs the pipeline in an isolated folder and checks it against saved results.

## 1. Environment

The published numbers used Python 3.13.1, jax 0.4.35 on CPU. A plain `pip install .` pulls a newer JAX, which
does not reproduce the golden results bit for bit. The full runs on JAX 0.6.2 and 0.12.2 (2026-12-27, other packages
pinned) gave the same picks behind the chapter figure, and figure data within the test tolerances. Other picks can flip
between near-tied fits, mostly in the arms with a fitted rate offset (`kofL2`). For an exact match, install pinned to
`uv.lock` (this is the environment `e2e.sh smoke` was verified in):

```bash
git checkout-index -a --prefix=<ISO>/src/                    # from a clean checkout of the release commit
(cd <ISO>/src && uv export --frozen --no-hashes --no-emit-project -q > <ISO>/requirements.lock.txt)
uv venv -q -p 3.13.1 <ISO>/venv
VIRTUAL_ENV=<ISO>/venv uv pip install -q -r <ISO>/requirements.lock.txt
(cd <ISO>/src && VIRTUAL_ENV=<ISO>/venv uv pip install -q --no-deps .)
```

Run every command below from the repository root (`<ISO>/src`) with `<ISO>/venv/bin/python -I`. Always use a
non-editable install and `-I`, so no stray `PYTHONPATH` or working-directory module shadows the package.

**Shrinking optimiser step (2026-12-26).** The fits shrink the frame-weight step along a cosine from 0.1 to 1 % of it
(`FRAME_STEP_DECAY_FINAL` in `run_moprp_recipe_sidecars.py`). With a constant step the fits never settle, and rounding
differences between processor types grow into different picks. The `golden` bundle (version 2) comes from these fits,
run on an AVX-512 node. The thesis chapter text and figures of 2026-12-21 quote the earlier constant-step fits
(version 1, in the git history of `bundle.yaml`), so some quoted numbers differ slightly from this bundle; for example
the p3 recovery gain with the restraint on AF2_filtered is 0.29 instead of 0.32 points. The rate offsets of the
`_kofL2_` arms still take a constant step, so their picks still depend on the processor type; the narrative figure
uses none of them.

## 2. Data

Large inputs are not in git. They are three versioned tarballs described in `bundle.yaml` (sha256 is checked on
unpack). `unpack` downloads them from Google Drive via `gdrive_id` (needs `pip install gdown`; folder: https://drive.google.com/drive/folders/1_VKVyjodQPiDM-1aA2BsYHvgv4j0hwMe);
pass `--tarball <file>` to use a local copy instead.

| tier | sha256 | size | unpacks into | needed for |
|---|---|---|---|---|
| `inputs` | `a8686144f63fc24478f49afbe62958a31607ed9ff5cd40f377475e1dd9cb3d6e` | 0.5 MB | example dir | everything (peptide data, A101/k109 features, template config, His-offset summary, state-ratio targets, cluster tables) |
| `golden` | `ba29d126fb04c126560f550ff771890a74caa3c145cca890e4ef5973004a7626` (version 2) | 16 MB | example dir | `smoke`, `plot` (regression references from `_moprp_bv_prior_20261116`: manifest, bv_priors, p0 variants, one fit, four selection tables, narrative-bar csvs, 19 histories for p1/p2) |
| `study` (optional) | `1b00f8ecd47ff28fcd16ecc17912837166448e45928d2f1c943b7758f0b8805c` | 0.4 MB | repository root (`root: repo`) | `hierarchy`; if present, `prepare` also cross-checks the tracked inputs against it |
| `raw` (optional) | `68000d0ea6bc3cff4a600950b92d1dac8df35155da8facc5b49066588a8b8ad5` | 4 MB | example dir | `features` (the two 500-representative pool trajectories, the frame-4334 PDB, the HDXrate intrinsic rates) |

```bash
for t in inputs golden study; do
  python -I -m jaxent.examples.common.bundles unpack 2_CrossValidation $t --dest <ISO>/src
done
python -I -m jaxent.examples.common.bundles verify 2_CrossValidation inputs --root <ISO>/src   # also golden / study
```

Tracked in git (not in a bundle): `data/MoPrP_recipe_inputs/` (logp0 files, `recipe_inputs.json`, `p0_hierarchy/`
including `p0_hierarchy.json`) and `data/_MoPrP/expfact_kint_pH4p4_298K_min.dat`.

Upstream of the bundles (not re-run by `e2e.sh`): the raw AF2 pools and the 500-representative clustering
(`data/cluster_traj.sh`, `analysis/cluster_LocalFeatures_PUF.py`) and the peptide table (`data/extract_data_ValDX.py`).
The per-frame features (`fitting/jaxENT/featurise_CrossVal_MSAss_Filtered.py`, A101 numbering, HDXrate poly pD 4.0
298 K intrinsic rates "k109", argv in each feature directory's `manifest.json`) are rebuilt from the `raw` tier by
`e2e.sh features`. The bundle `inputs` description lists each file's origin.

## 3. Pipeline

`OUT` is a scratch directory outside the repository; `R=jaxent/examples/2_CrossValidation/fitting/jaxENT/run_moprp_recipe_sidecars.py`.
Campaign directory = `$OUT/campaign`. Flags below are from the manifest `fit_phases` (fits) or inferred (see section 6).

1. **Prepare** (`--phase prepare`; seconds). Builds features, block folds, precision and the state hierarchy p0 from
   the tracked `data/MoPrP_recipe_inputs`. Target construction: `moprp.dexp` is 15 timepoints (rows) x [label + 14
   peptides]; `moprp.weights` is the same grid holding 1/sigma per cell; `moprp.times` is 0 plus 15 times in hours
   (the runner multiplies by 60 for minutes); `_output/MoPrP_segments.txt` gives the 14 structure-numbered segments
   (5-10 ... 95-101). Features cover 97 residues (A101 numbering, k109 intrinsic rates in min^-1). Uncertainty: per-peptide pooled sigma_p = max(sqrt(mean_t (1/w)^2), 0.0586),
   precision diag(1/sigma_p^2). Fixed BV parameters bc 0.35, bh 2.0, `peptide_trim` 2, row-normalised sparse map,
   frame-uptake averaging, loss `hdx_uptake_sigma_MSE_loss`. Folds: 6 contiguous block folds (cuts 45|60, 31|32, 75|75,
   each direction). State definitions: `config.yaml` `scoring.state_mapping` (Folded, PUF1, PUF2, PUF3, unfolded) with the
   frame assignments in the bundled `*_frame_to_cluster.csv` tables; targets in `analysis/state_ratios.json` (two-state dG
   2.2 / 3.1 kcal/mol) and `analysis/state_ratios_cumulative.json` (cumulative convention).
2. **Opening hierarchy** (`hierarchy`). `data/build_moprp_p0_hierarchy.py` rebuilds `p0_hierarchy.json`, the three
   `hierB/hierC/hierQ70` p0 variants and `state_ratios_cumulative.json` from the study tier (`d0_common` lives in the
   study tier, not in the repository). Segments are typed PUF1 {127-132, 133-148, 197-204, 197-206, 217-223}, PUF2
   {149-153, 154-167, 155-162}, global {205-212}; targets are geometric-mean opening probabilities per level
   (dG_op 2.2 +- 0.2, 3.1 +- 0.5 kcal/mol; Moulick 2015). The chapter uses hierC. The tracked file is what the fits
   use; the rebuild is a check (needs the study tier, run from the repository root).
3. **BV priors** (minutes). `--phase pool-prior --prior cal-pool-offset` (both ensembles pooled 50/50 at hierC p0,
   residues of peptides 60-74 and 68-75 left out of the median calibration; delta -3.300), then
   `--phase his-prior --prior cal-poolhis-offset`: the His186-region correction (mouse numbering; His64 in the 101
   construct), a fixed PROPKA offset theta = +2.40 on the amide rates of residues 62-75 (`analysis/_moprp_his_offset_expfact0_20261122/summary.json`).
4. **Fits** (fit_phases, 2026-11-22 to 2026-11-28; `--jobs 10`; 33 strengths S = logspace(-3.5, 0.5, 33), 5000 Adam steps,
   2 ensembles x 6 folds per arm = 396 fits per arm). Arms behind the reported bars (arm suffix `_cal-pool|poolhis-offset-frameuptake`):
   - `kl_hierCsoft_{p0,u}_adam0.1_cal-pool-offset-frameuptake[_xa2C]` (4 arms, 11-22): soft restraint, pooled delta;
     `_xa2C` drops 60-74 / 68-75 from training and scoring; `u` = KL to uniform from uniform, `p0` = KL to hierC p0.
   - `kl_hierCsoft_{p0,u}_adam0.1_cal-poolhis-offset-frameuptake` (2 arms, 11-23): His correction, all 14 peptides.
   - **p1-prior** (needs the pool selection, step 5) then `kl_hierCp1soft_p0_adam0.1_cal-poolhis-offset-frameuptake[_kofL2_{0.01,0.1,1}]` (4 arms, 11-24).
   - restraint-off arms (15, 11-25/26): `kl_hierC_{p0,u}_adam0.1_...` and `kl_hierCp1_p0_adam0.1_...`, each plain and `_kofL2_{1,0.1,0.01,0}`.
   - **p2-prior** (needs the p1 selection) then `kl_hierCp2soft_p0_adam0.1_...` and `kl_hierCp2_p0_adam0.1_...` with `--split-type blocks` (2 arms, 11-28).
5. **Select** (`analysis/select_moprp_recipe_sidecars.py`; 150-1830 s each). Rule D (fewest Sidak-flagged held-out |z|,
   ties by F = chi2/2 + KL), ESS >= 10 %, 6 folds. Four analysis directories: `_moprp_pool_xa2C_20261122`
   (`--score-exclude xa2C`), `_moprp_p1_20261124`, `_moprp_nosoft_20261126`, `_moprp_p2_rw_20261128`.
6. **Plot** (`analysis/plot_moprp_narrative_bars.py`, seconds). Reads those four `selection.csv`; writes
   `narrative_{change_from_prior,absolute,weights_change,weights_absolute}.{png,pdf,svg}` plus `narrative_folds.csv` and
   `narrative_summary.csv`: p0 (oracle) -> p1 -> p2 -> p3, mean +- SD over folds.

**Uptake-only versus opening-restraint.** Same prior and start, restraint slot on or off. Restraint on (`soft`, a
Gaussian on the logit-opening free energy of the PUF1/PUF2 levels, sigma 0.2 / 0.5 kcal/mol): `kl_hierCsoft_*`,
`kl_hierCp1soft_p0_*`, `kl_hierCp2soft_p0_*`. Uptake only (restraint off; the KL term to p0/p1/p2 remains): `kl_hierC_{p0,u}_*`,
`kl_hierCp1_p0_*`, `kl_hierCp2_p0_*`. Bars 3 and 4 show soft vs "no soft". The `u` in arm names means uniform start, not "uptake".

Cost (manifest `fit_wall_seconds`, 10 jobs, about 60 core-seconds per fit): pool arms 9.5 ks, his arms 4.8 ks, p1 arms 9.9 ks,
restraint-off arms 19 ks, p2 arms 5 ks; the chapter chain is 10,692 fits, about 13 h wall plus roughly 40 min of selections.
The whole `_moprp_bv_prior_20261116` campaign (118 arms, 46,728 specs, 136 GB, 56 h fit wall) is not replicated by `e2e.sh`.

## 4. Running it

```bash
export PY=<ISO>/venv/bin/python OUT=/abs/scratch/moprp_e2e JOBS=10
bash jaxent/examples/2_CrossValidation/e2e.sh smoke       # minutes
bash jaxent/examples/2_CrossValidation/e2e.sh splits      # seconds: prepare + splits phases, every fold set against golden
bash jaxent/examples/2_CrossValidation/e2e.sh features    # seconds, needs raw: A101/k109 features against inputs (exact)
bash jaxent/examples/2_CrossValidation/e2e.sh hierarchy   # needs the study tier
bash jaxent/examples/2_CrossValidation/e2e.sh plot        # GOLDEN=1: golden selection csvs -> narrative bars
bash jaxent/examples/2_CrossValidation/e2e.sh all         # HPC: priors, fit chain with selections, plot from $OUT
E2E_DRY_RUN=1 bash .../e2e.sh all                         # print every command only
```

`OUT` must be an absolute path outside the repository. Stages `priors`, `fits`, `select` run one part of the chain.

## 5. Regression testing

- `smoke`: prepare, pool-prior, his-prior and one fit (AF2_MSAss, `kl_hierCsoft_p0_adam0.1_cal-poolhis-offset-frameuptake`,
  block fold 0, S index 0). `bv_priors.json` entries are compared as data (numbers to 1e-9, keys named `source` ignored) and the fit with
  `python -I -m jaxent.examples.common.compare_runs` (weights, parameters, losses and the full trajectory).
  Then `p1-prior` / `p2-prior` run from the golden selection csvs and the produced `p0/hierC_p1`, `p0/hierC_p2` npz arrays
  are compared with golden by the same script. Bitwise identical on the processor type that made it (AVX-512 nodes of
  one cluster); another type passes within the limits listed in that script (frame weights 0.0005 %). Exits non-zero on mismatch.
- `plot` (alias `figures`): regenerates the narrative figures and compares their plotted numbers (`narrative_folds.csv`,
  `narrative_summary.csv`) with golden through `figure_data.yaml`: identical with `GOLDEN=1`, within the figure tolerances
  with `GOLDEN=0`.
- `features`: reruns `featurise_CrossVal_MSAss_Filtered.py` with the `manifest.json` argv of `_featurise_a101_k109`
  and `_featurise_a101_k109_single4334` and requires their arrays and topologies exactly (`manifest.json` itself holds
  paths and times and is not compared).
- `hierarchy`: rebuilt `p0_hierarchy.json` (ignoring `built_utc`), p0/indicator txt files and `state_ratios_cumulative.json` equal the tracked/bundled copies.
- Full run on HPC: `all` (ends with `plot` at `GOLDEN=0`, so the narrative numbers are checked within the figure tolerances:
  recovery 0.5 points, ESS 0.5 points, chi2 1 % relative, flags exact, KL 0.01); `pytest jaxent/tests/e2e -m e2e_full` also requires the
  strengths behind the figure (rule D, final states, no `_kofL2_` arms) to equal golden and lists differences in the others.

## 6. Caveats

- The argv of the pool-prior, his-prior, p1-prior, p2-prior phases and of every selection run was not recorded
  (the manifest holds only `fit_phases` and `p0_added`). The commands in `e2e.sh` are inferred from the script flags and
  the saved selection tables (candidate arms per directory; `excluded = 60-74;68-75` throughout the pool directory implies
  `--score-exclude xa2C`); the inferred prior commands reproduce the golden priors and p0 arrays exactly, selection
  commands were not re-run against golden.
- `analysis/state_ratios_cumulative.json` existed only in the `asyn-recipe-rerun` worktree; it is now in the `inputs` bundle
  (and regenerated by `hierarchy`). `select_moprp_recipe_sidecars.py` fails without it.
- p1 and p2 are fold means of picks over the same block folds, so their held-out scores are not out-of-sample.
- The study tier is optional: without it `prepare` runs from the tracked inputs, and `p0_hierarchy.json` cannot be rebuilt.
- Campaign manifests store absolute paths; a campaign directory is not relocatable.
