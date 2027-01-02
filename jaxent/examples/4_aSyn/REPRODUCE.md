# Reproducing the alpha-synuclein example (conditions and sampling)

Residue-level BV protection-factor reweighting of seven MD ensembles (Tris-MD, Control-MD at 1.0 / 0.5 / 0.25 us,
Shaw-MD) against four buffer conditions of the experimental rate data (Tris_only, Extracellular, Intracellular,
Lysosomal): "offset71" campaigns, reverse-KL, 2000 steps, 3 splits, GCI selection. `e2e.sh` reruns it from the
bundles; this page lists every step, what the bundle provides and what must be rerun from raw data.

## Environment

Python 3.13.1, pinned to `uv.lock` (JAX 0.4.35, CPU). Plain `pip install .` pulls a newer JAX, which does not
reproduce the golden results bit for bit. The full runs on JAX 0.6.2 and 0.12.2 (2026-12-27, other packages pinned) gave
the same picks for all seven ensembles, and figure data within the test tolerances.
(`calibrate_bv_scale_aSyn.py` failed on 3.13 until the f-string fix on this branch.)

```bash
ISO=/abs/path/outside/repo/iso
(cd <repo> && git checkout-index -a --prefix="$ISO/src/")          # or any clean checkout
(cd "$ISO/src" && uv export --frozen --no-hashes --no-emit-project -q > "$ISO/requirements.lock.txt")
uv venv -q -p 3.13.1 "$ISO/venv"
VIRTUAL_ENV=$ISO/venv uv pip install -q -r "$ISO/requirements.lock.txt"
(cd "$ISO/src" && VIRTUAL_ENV=$ISO/venv uv pip install -q --no-deps .)
```

Run everything with `$ISO/venv/bin/python -I` from a directory outside the checkout (the scripts resolve their own paths).

**Shrinking optimiser step (2026-12-26).** The fits shrink the frame-weight step along a cosine from 0.1 to 1 % of it
(`--frame-step-decay-final 0.01`, set by `run_two_stage_BV_aSyn_conditions.py`). With a constant step the fits never
settle, and rounding differences between processor types grow into different picks. The `golden` bundle (version 2)
comes from these fits, run on an AVX-512 node. The thesis chapter text and figures of 2026-12-21 quote the earlier
constant-step fits (version 1, in the git history of `bundle.yaml`), so some quoted numbers differ slightly from this
bundle; 5 of the 336 selected strengths change, 1 of them under a GCI rule (`ruleD_gci_ens`).

## Data

Bundles are defined in `bundle.yaml`; tarballs `4_aSyn-<tier>-v<version>.tar.gz`. `unpack` downloads them from Google Drive
via `gdrive_id` (needs `pip install gdown`; folder: https://drive.google.com/drive/folders/1_VKVyjodQPiDM-1aA2BsYHvgv4j0hwMe); Zenodo later.

| tier | sha256 | contents |
|---|---|---|
| inputs | `71637a2916ed421db2999090a4284e197700ee1459e6596a1100654e3eb1b20a` | features + topology for the 7 ensembles, residue targets/sigma/k_obs for 4 conditions, `seqclu3_strat_segment_noNtip` splits + `precision_measured.npz`, N_eff table, workbook (251 MB, 94 files, no trajectories) |
| golden (version 2) | `8c5b58e9b64aac7802ef8cfbe802ee49d649166cb98d0b4bdf4bbd9fd7116aee` | per campaign: manifest, `_selection/{candidates,picks}.csv`, extracted weights per rule, stage-1 `fixed_bv_params.json` and `calibration.csv`; plus the smoke reference fit (65 MB, 373 files) |
| figures (version 2) | `f1600eb5226b9d0d7fe546cf1740ae2bf98ff931db30b25936defd81f36c30a5` | for the chapter figures: shape-space axes, GMM and coarse cluster labels of the 7 ensembles (`data/_cluster_inertia*`), the 3 reference PDBs, and `golden_figure_data/` (the numbers each figure plots) (18 MB, 148 files) |
| raw (optional) | `be9e26fa0047efef6ebc9b0cb161f2092766c5b7b3b539294b6c2570bee05313` | for `e2e.sh features` only: the 9 Tris-MD and 9 Control-MD replicate trajectories, their topologies, the combined Shaw-MD trajectory with topology and `frame_sources.csv` (2.5 GB, 24 files) |

```bash
cd /tmp                                    # never run from inside the unpacked data
for t in inputs golden; do
  $ISO/venv/bin/python -I -m jaxent.examples.common.bundles unpack 4_aSyn $t --dest "$ISO/src"
done                                       # add --tarball <file> to use a local copy
$ISO/venv/bin/python -I -m jaxent.examples.common.bundles verify 4_aSyn inputs --root "$ISO/src"
```

The raw trajectories (upstream steps 1 and 3) are in the optional `raw` tier; the PED PDBs Shaw-MD was joined from are not
(download PED00543-5 from the PED). The chapter figures do not read the trajectories: the
free-energy plots skip the trajectory analysis and use the shape-space files of the `figures` tier. Tris-MD and
Control-MD (3 starting families x 3 replicates x 120 ns per condition, 108 chunks of 20 ns each) come from the lab
cluster; assembly and the 2026-11-05 Control-MD repair are in `data/CONTROL_MD_PROVENANCE.md`. Shaw-MD is the
separate DE Shaw collection PED00543-5 (Borthakur 2025; a99SB-disp, C36m, C22*; 3 x 30 us, 8993 frames used).
Provenance warning: the Control-MD topology PDB was in PDB atom order while the xtc is in GROMACS order (found
2026-11-11, fixed by rebuilding the topology from `md.gro`); all Control-MD features/clusters in the bundle are from
after the fix. Use `md.gro`-ordered topologies if you re-featurise.

## Pipeline

Cost column: provided = in `inputs` bundle, rerun = needs raw trajectories. Paths relative to this directory.

1. **Trajectories** (rerun from `raw`). Tris/Control combined xtc: rod1-3, coil1-3, hairpin1-3. Proportional 0.25 / 0.5 us prefixes:
   `bash data/truncate_trajectories.sh`. `python data/assemble_md_trajectories.py --condition tris|control --out-dir <dir>`
   writes all three from the replicates, byte for byte as the chapter's files (Tris-MD 1.0 us joined as `gmx trjcat -cat`
   does, the others through MDAnalysis as they were made; see its docstring for why this matters; `e2e.sh features`). Shaw-MD: `python data/combine_shaw_trajectories.py`
   (writes `shaw_top.pdb`, `shaw_all_combined.xtc`, `frame_sources.csv`).
2. **Targets** (provided). `python data/extract_PF.py` reads `data/_aSyn/ac2c03183_si_002.xlsx` via `aSyn_k_obs.csv`
   (k_obs per ms x 1000, bradykinin normalisation undone, k_int bradykinin-corrected by `data/calibrate_kint_bradykinin.py`)
   and writes `aSyn_PF_<cond>.{npz,json,csv}` and `aSyn_PF_sigma.csv` (sigma = SD/k_obs). Residues 2-9 are masked later, in
   the splits. Its defaults point at `_cluster_aSyn/` inputs that are not in the bundle; the outputs are.
3. **Features and shape model** (provided: features, rebuilt exactly by `e2e.sh features`; clusters not bundled). Featurise each combined xtc with
   `jaxent-featurise --top_path <top> --trajectory_path <xtc> --output_dir <dir> --name <n> bv --switch --peptide_trim 0`
   (settings of `data/featurise_benchmark.sh`; Shaw: same, see `combine_shaw_trajectories.py` docstring). Shape model, 20-component
   GMM on full Tris-MD: `python data/inertia_moments_clustering.py --top-pdb <tris top> --traj-xtc <tris_all_combined.xtc> --absolute-paths
   --gmm-select-bic --method gmm` (the docstring command; `--n-clusters` defaults to 20, BIC cap `--gmm-max-components` 20),
   output `data/_cluster_inertia/`. Projection onto the same GMM: `python data/cluster_benchmark_ensembles.py [--overwrite]`
   (Tris/Control truncations and Control 1.0 us) and `python data/project_tris_clusters.py` (Control, AF2, Shaw; module-level script,
   hard-coded paths). The offset71 fits do **not** read cluster outputs; only the figures do.
4. **Splits and stage 1** (splits provided; stage 1 rerun by `e2e.sh`).
   `python fitting/make_stratified_segment_splits_aSyn.py --n-clusters 3 --name seqclu3_strat_segment_noNtip`
   (needs `_datasplits/<cond>/sequence_cluster_noNtip/precision_measured.*`, not bundled; output provided). Stage 1 per ensemble:
   `python fitting/calibrate_bv_scale_aSyn.py --out <out>_stage1 --approach offset --anchor 71-76 --features-dir <features>`,
   one ln PF offset per ensemble-condition pair, bc/bh fixed at 0.35 / 2.0.
5. **Campaigns** (rerun from bundle). Seven, one per ensemble, 4 conditions x 12 strengths x 3 splits = 144 fits each:
   `python fitting/run_two_stage_BV_aSyn_conditions.py --stage1 scale20-80 --bv-approach offset --anchor 71-76 --loss SigmaMSE
   --precision-name precision_measured.npz --split-type seqclu3_strat_segment_noNtip --features-dir <features> --n-steps 2000
   --jobs 10 --out <out>` (reverse-KL, inner step 0.1 shrinking to 0.001). Strengths `SCALE_MAXENT` = 0.3 0.5 0.7 1 1.5 2 3 4 6 10 20 50, identical to
   the list in the chapter and in each golden `scale_campaign_manifest.json`. The 2026-12-08 run took 01:06-03:37
   (shaw 4.6 min, tris1.0us 41.6, control1.0us 41.5, tris0.5us 20.5, control0.5us 20.4, tris0.25us 10.7, control0.25us 10.8 min), jobs=10.
   Output ~17.8 GB (144 hdf5 per ensemble); re-runnable (an ensemble whose `<out>.campaign.log` has `SCALE_CAMPAIGN_DONE` is skipped).
6. **GCI selection** (rerun). `run_two_stage` ends by calling `analysis/select_asyn_residue_pf.py` with the right flags; `e2e.sh select`
   repeats it: `--runs <out> --stage1 <out>_stage1 --conditions ... --split-type seqclu3_strat_segment_noNtip --loss SigmaMSE
   --features-dir <features>`. The script defaults (`sequence_cluster`, `MSE`, Tris-MD features) are wrong for this campaign. Rules:
   `ruleD_gci` (ESS >= 10 %, fewest Sidak-flagged residues, then min F), `ruleD_gci_ens`, `val_mse_min`, `val_sigma_mse_min`. Writes
   `_selection/{candidates,picks}.csv` and `_extracted/<rule>/*_selected.npz`.
7. **Figures** (`figures` tier; no trajectories). Free-energy plots per ensemble: `analysis/plot_feature_distributions_aSyn_conditions.py`
   (flags of `fitting/campaign_records/_plot_offset_20261207.sh`; with `--plots free_energy` the xtc, topology PDB, C-tail Rg and macro labels
   are not read, only `shape_axes.npy`, `cluster_labels.npy` and the selected weights). Then `analysis/composite_tris_md_standard_aSyn.py --ensemble
   {tris,control,shaw}-offset71 --fit-root <root> --out <dir>` (fit quality / conditions), `analysis/compare_md_truncations_aSyn.py
   --bv-approach offset71 --fit-root <root> --out <dir>` (coarse populations; needs only `coarse_cluster_labels.npy`) and
   `analysis/composite_fig6_truncations_aSyn.py --bv-approach offset71 --fit-root <root>` (truncations).
   `<root>` holds dirs named `_resPF_offset71_seqclu3_<name>_SigmaMSE_2000_20261208`; `e2e.sh figures` builds one of symlinks under
   `$OUT/figures/_fitroot` and writes every figure under `$OUT/figures`.

## Regression testing

- Smoke (minutes, local): `OUT=<abs> PY=$ISO/venv/bin/python bash e2e.sh smoke`. Stage 1 for shaw and tris0.25us compared as JSON with golden;
  the shaw / Tris_only / split 000 / strength 1.0 fit compared with `jaxent.examples.common.compare_runs`: bitwise identical on
  the processor type that made it (AVX-512 nodes of one cluster); another type passes within the limits listed in that script
  (frame weights 0.0005 %).
- Splits (seconds, local): `bash e2e.sh splits` rebuilds `seqclu3_strat_segment_noNtip` for the four conditions with
  `fitting/make_stratified_segment_splits_aSyn.py` into `$OUT/splits` and compares it with the bundled splits
  (`jaxent.examples.common.compare_outputs`; the plot is only reported). The precision files are copied from the bundle, not rebuilt.
- Features (about 40 min, local; needs `raw`): `bash e2e.sh features` joins and cuts the replicates, featurises the 7
  ensembles (`ENSEMBLES` limits it) into `$OUT/features` with the flags of step 3 (topologies: Tris
  `md_mol_center_coil.pdb`, Control `md_with_chain.pdb`, Shaw `shaw_top.pdb`) and requires the arrays and topologies of
  the `inputs` features exactly. The joined trajectories (about 4 GB) are deleted once every ensemble matches.
- Full (HPC): `bash e2e.sh campaign` then `bash e2e.sh select`; every rule must pick the strengths in the golden `picks.csv`
  (`jaxent.examples.common.compare_picks`; small drifts in the other columns are listed). The 144 raw fits per campaign are not bundled, only the selected weights. `ENSEMBLES="shaw"` limits a run;
  `E2E_DRY_RUN=1` prints the commands.
- Figures (about 3 min, local; needs the `figures` tier): `bash e2e.sh figures` regenerates every chapter figure (free-energy
  plots of the 7 ensembles x 4 rules, truncation populations, the three standard composites, fig 6) under `$OUT/figures`
  and compares the numbers they plot with `golden_figure_data/` through `figure_data.yaml`: every drawn hexagon (F, dF, SD in kT),
  the coarse populations and ddF per split, composite panel E. `FROM=golden` (default) plots the golden selections and requires
  identical numbers (to 1e-12, for rounding between processor types); `FROM=run` plots this run's
  campaigns within the figure tolerances (F/dF/ddF 0.1 kT, populations 0.01, ESS 0.5 points). `all` ends with `FROM=run figures`.

## Caveats

- Featurisation and clustering argv were not recorded for the campaign. The step 3 featurisation command (from
  `data/featurise_benchmark.sh`) rebuilds the bundled features exactly (`e2e.sh features`); the clustering command is
  from a script docstring and may not match the original run.
- `analysis/ensemble_neff_walk.py` produced the N_eff table (bundled); its argv was not recorded. `select` uses the replicate-bracket N_eff of
  Tris-MD for every ensemble.
- Golden manifests record absolute paths of the original machine; they are references only.
- Without the `raw` tier only steps 4-6 and the `compare_md_truncations` figure inputs can be rerun (the latter also needs the cluster labels).
- The campaign ran from an uncommitted worktree state; the golden hashes pin the results, not a commit.
