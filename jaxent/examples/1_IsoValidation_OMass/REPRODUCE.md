# Reproducing the TeaA synthetic population recovery

TeaA has known open/closed populations (40 % open, 60 % closed), so synthetic HDX-MS uptake with known noise tests
whether the reweighting recipe (sigma-weighted MSE, reverse-KL to a prior divided by a strength S, rule D / GCI
selection) recovers them. Two ensembles (ISO_BI with open/closed, ISO_TRI with an intermediate), two noise levels,
three noise seeds, three sequence-clustered splits and 41 strengths give 1,476 fits per campaign. See the TeaA
section of the thesis chapter ("TeaA: synthetic population recovery") for the scientific framing.

Paths below are relative to this example directory, `jaxent/examples/1_IsoValidation_OMass/` (call it `E`).

## 1. Environment

The published numbers were produced with Python 3.13.1, jax 0.4.35, jaxlib 0.4.34 and optax 0.2.4 on CPU.
The code needs Python >= 3.11. A plain `pip install .` resolves a newer JAX, which does not reproduce the golden
results bit for bit. The full runs on JAX 0.6.2 and 0.12.2 (2026-12-27, other packages pinned) gave the same picks, and
figure data within the test tolerances. For an exact match, install pinned to `uv.lock`:

```bash
cd <repo root>
uv export --frozen --no-hashes --no-emit-project -q > requirements.lock.txt
uv venv -q -p 3.13.1 .venv-repro
VIRTUAL_ENV=$PWD/.venv-repro uv pip install -q -r requirements.lock.txt
VIRTUAL_ENV=$PWD/.venv-repro uv pip install -q --no-deps .      # non-editable, as in the verified smoke run
```

Run scripts with `.venv-repro/bin/python -I` from outside the repository (all paths are resolved from the script
location, not the working directory).

**Shrinking optimiser step (2026-12-26).** The fits shrink the frame-weight step along a cosine from 0.1 to 1 % of
it (`FRAME_STEP_DECAY_FINAL` in `run_iso_recipe.py`). With a constant step the fits never settle, and rounding
differences between processor types grow into different picks. The `golden` bundle (version 2) comes from these
fits, run on an AVX-512 node. The thesis chapter text and figures of 2026-12-21 quote the earlier constant-step
fits (version 1, in the git history of `bundle.yaml`), so some quoted numbers differ slightly from this bundle;
mean recovery changes by at most 0.03 points per round and layout.

## 2. Data

| Tier | Contents | sha256 (`bundle.yaml`) |
|---|---|---|
| `inputs` (88 files) | candidate-ensemble features (`fit_features`), synthetic targets with all noise realisations (`target_frame_uptake`), the `seqclu3_pairs` splits (residue and pepsin-groups), cluster assignments, reference PDB | `c0347c27...adcd7d8` |
| `golden` (224 files) | manifests and `_selection` tables of the four campaigns, round-1 runs pooled into the round-2 priors, the round-2 smoke-test runs | `39bbc279...1ee5a8d` |
| `raw` (6 files, 60 MB; optional) | the two candidate-ensemble trajectories (stride-20 slices) and the intrinsic rates `featurise_ISO_TRI_BI.py` reads: only for `e2e.sh features` | `579952d8...2392935` |

Full hashes: `c0347c2783e9d92d577e2fdb095102c35635fb6eaaad6a6b0ec304c81adcd7d8` (inputs),
`39bbc2794087d5e52d980039c670654fbf1fe4490b06f70c259ed18681ee5a8d` (golden, version 2),
`579952d8e68e7ca0c4e91d068bc91889c728f0321a9756017248b16dd2392935` (raw). `unpack` downloads each
tarball from Google Drive (`gdrive_id` in `bundle.yaml`; needs `pip install gdown`; folder: https://drive.google.com/drive/folders/1_VKVyjodQPiDM-1aA2BsYHvgv4j0hwMe).
To use a tarball you already have, add `--tarball /path/to/1_IsoValidation_OMass-<tier>-v<version>.tar.gz`.

```bash
PY=.venv-repro/bin/python
for t in inputs golden; do
  $PY -I -m jaxent.examples.common.bundles unpack 1_IsoValidation_OMass $t --dest <repo root>   # sha256 is checked against bundle.yaml
done
$PY -I -m jaxent.examples.common.bundles verify 1_IsoValidation_OMass inputs --root <repo root>
```

The upstream steps (step 3.1 only) need the raw Bradshaw trajectories, packaged as `iso_validation_data.tar.gz`
and unpacked with `unpack_iso_validation_data.py`. They are not needed for anything else.

## 3. Pipeline

Campaigns live in `E/fitting/jaxENT/_self_consistent_iso/`. `e2e.sh` runs steps 3-6 for you
(`OUT=<abs dir outside the repo> PY=... LAYOUT=residue|pepsin bash e2e.sh round1|select|round2|all`).

**1. Upstream (provided by `inputs`).** Built from the raw trajectories by
`data/extract_OpenClosed_clusters.py` (-> `data/_clustering_results`), `fitting/jaxENT/featurise_ISO_TRI_BI.py
--kint-provider jaxent` (-> `fit_features`), `data/generate_iso_targets.py` (-> `target_frame_uptake`, including all
noise realisations) and `splitdata_ISO.py` (step 2). The exact argv of these upstream runs was not recorded; only
the `--kint-provider jaxent` option and the output locations are known. `fit_features` is verified: from the `raw`
bundle, `featurise_ISO_TRI_BI.py --kint-provider jaxent` (fixed trajectory paths and timepoints) rebuilds it exactly
(`bash E/e2e.sh features`, section 4). The clustering, the targets and the intrinsic-rate source
(`data/_self_consistent_target_features`, from the full reimaged trajectories) are not rebuilt: use the bundle.

**2. Splits (inputs provided).** Three sequence-clustered splits, made on the noiseless target:
`python fitting/jaxENT/splitdata_ISO.py --split-types sequence_cluster_stratified --n-clusters 3 --strata pairs`
(`--num-splits` defaults to 3). The pepsin splits add `--overlap-groups`. The other options were not recorded, but
`--dfrac-file`/`--segs-file` = `target_frame_uptake/<residue|pepsin>/target_dfrac.dat`/`target_segs.txt` (the noiseless
target in `inputs`), `--features-dir fit_features --ensemble iso_bi` rebuild both outputs, `datasplits_seqclu3_pairs`
and `datasplits_seqclu3_pairs_pepsin_groups`, byte for byte (`bash E/e2e.sh splits`, section 4).

**3. Round 1 (uniform prior).** Residue layout, campaign `recipe_seqclu3_pairs_20261202`:
```bash
$PY -I E/fitting/jaxENT/run_iso_recipe.py --phase prepare --output-dir $OUT/round1 \
    --splits-dir E/fitting/jaxENT/_self_consistent_iso/datasplits_seqclu3_pairs/sequence_cluster_stratified --s-grid-n 41
$PY -I E/fitting/jaxENT/run_iso_recipe.py --phase fit --jobs 10 --output-dir $OUT/round1
```
Pepsin layout (`recipe_seqclu3_pairs_pepsin_20261203`) adds `--layout pepsin --normalize-sparse-map-rows` and
`--splits-dir .../datasplits_seqclu3_pairs_pepsin_groups/sequence_cluster_stratified`. Cost: 1,476 fits;
the recorded fit wall time with 10 jobs was 10,720 s (residue) and 11,076 s (pepsin), about 3 h each.
Golden: `recipe_seqclu3_pairs_20261202/{manifest.json,_selection}` in the `golden` bundle.

**4. Selection.** `$PY -I E/analysis/select_iso_recipe.py --runs $OUT/round1` writes `_selection/{candidates,picks,
summary}.csv`. Always pass `--runs`: its default points at an old campaign (`recipe_seqclu3_20261114`).
Expected: the same strength as the golden `picks.csv` for every rule; the `oracle` rule can differ on another processor type.

**5. Round 2 (prior pooled from round-1 `ruleD_gci` picks).**
```bash
$PY -I E/fitting/jaxENT/run_iso_recipe.py --phase prepare --output-dir $OUT/round2 --splits-dir <as above> \
    --s-grid-n 41 --prior-from $OUT/round1 --prior-rule ruleD_gci
$PY -I E/fitting/jaxENT/run_iso_recipe.py --phase fit --jobs 10 --output-dir $OUT/round2
```
Campaign `recipe_seqclu3_pairs_round2_20261205` (pepsin: `..._pepsin_round2_20261205`). Recorded fit time with 10
jobs: 11,007 s (residue), 11,151 s (pepsin), about 3 h each. Round-2 held-out scores are not independent of the
data, because the pooled picks were fitted on every split's training residues (accepted and labelled in the
manifests). Then run selection again with `--runs $OUT/round2`.

**6. Plots.** `$PY -I E/analysis/plot_iso_recipe_recovery.py --runs $OUT/round2` writes
`recovery_vs_strength`, `selection_vs_strength`, `strength_scatter_sigma<s>` and `selection_bars_sigma<s>`
(png and pdf) into `<campaign>/_selection/` (or `--out`), with the plotted numbers in `figure_data/*.csv`. Pass `--runs`
for round 1 as well to plot it.

## 4. Regression testing

- **Smoke (about 1 min per layout).** `OUT=<dir> PY=<venv python> LAYOUT=residue bash E/e2e.sh smoke`
  (and `LAYOUT=pepsin`) prepares round 2 from the golden round-1 picks, refits iso_bi / sigma 0.01 / seed 0 /
  split 0 / S index 18, and compares the history (weights, model parameters, losses, full trajectory) with the
  golden run and the four pooled priors with the golden ones via `jaxent.examples.common.compare_runs`. Bitwise
  identical on the processor type that made it (AVX-512 nodes of one cluster); another type passes within the limits
  listed in that script (frame weights 0.0005 %).
- **Splits (seconds).** `OUT=<dir> PY=<venv python> LAYOUT=residue bash E/e2e.sh splits` (and `LAYOUT=pepsin`)
  rebuilds the seqclu3 pairs splits with `splitdata_ISO.py` from the `inputs` bundle into `$OUT/splits_<layout>` and
  compares them with the bundled splits via `jaxent.examples.common.compare_outputs`: every file must have the same
  content (the plots are only reported).
- **Features (about 2 min; needs `raw`).** `OUT=<dir> PY=<venv python> bash E/e2e.sh features` runs
  `featurise_ISO_TRI_BI.py --kint-provider jaxent` on the `raw` trajectories into `$OUT/features` and requires the
  arrays and topologies of `fit_features` exactly (`pytest jaxent/tests/e2e -m e2e_features`).
- **Full campaign (HPC).** `bash E/e2e.sh all` (round 1, selection, round 2), once per layout, each fit phase
  about 3 h on 10 cores. It compares the new `picks.csv` with the golden one via
  `jaxent.examples.common.compare_picks`: every rule must pick the same strengths, except `oracle`, whose differences are
  listed. `all` ends with `FROM=run figures`.
- **Figures (about 30 s per layout).** `LAYOUT=residue bash E/e2e.sh figures` regenerates the round-1 and round-2
  figures into `$OUT/figures/` and compares the numbers they plot (`figure_data/*.csv`: per-strength means and SDs,
  priors, every final state, every pick, the bar means and SDs) with `golden_figure_data/` through `figure_data.yaml`.
  `FROM=golden` (default) plots the golden selection tables and requires identical numbers; `FROM=run` plots this run's
  campaigns and allows the figure tolerances (recovery 0.5 points, ESS 0.5 points, chi2 1 % relative, flags exact,
  selected S to 1e-9). Differences in the oracle picks and in the per-strength sweep (`paths.csv`, `points.csv`) are
  listed without failing.

## 5. Known caveats

- Campaign directories store absolute paths in their specs. Completion checks are relocatable, but a campaign
  moved between machines should be re-prepared rather than edited; the round-2 priors are read from
  `<campaign>/priors/`.
- The argv of the round-1 `prepare` phases, the splits and all upstream data generation was not recorded
  (the manifests record `fit` phases only); flags above come from the manifests' `settings`.
- `select_iso_recipe.py --runs` defaults to an old campaign; always pass it.
- A plain `pip install .` resolves newer JAX and changes results at the bit level.
