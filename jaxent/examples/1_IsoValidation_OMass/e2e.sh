#!/usr/bin/env bash
# End-to-end reproduction of the TeaA synthetic-recovery recipe (see REPRODUCE.md).
#
#   OUT=/abs/scratch/dir PY=/path/to/venv/bin/python bash e2e.sh smoke|splits|features|round1|select|round2|figures|all
#
#   splits   rebuild the seqclu3 pairs splits of $LAYOUT with splitdata_ISO.py from the noiseless target in the inputs
#            bundle (target_frame_uptake/$LAYOUT) and compare them with the bundled splits (exact; plots not checked).
#   features rebuild fit_features (iso_bi, iso_tri) from the trajectories of the raw bundle with featurise_ISO_TRI_BI.py
#            --kint-provider jaxent into $OUT/features and compare them with the inputs bundle (exact; any LAYOUT).
#   figures  regenerate the chapter figures and compare the plotted numbers (figure_data.yaml) with golden_figure_data/:
#            FROM=golden (default) from the golden selection tables, values must be identical; FROM=run from
#            $OUT/round{1,2}_$LAYOUT (after round1/select/round2), within the figure tolerances. `all` ends with it.
#
# Env: PY (default python, always called with -I), OUT (required, absolute, outside the repo),
#      JOBS (default 10), LAYOUT (residue|pepsin, default residue), E2E_DRY_RUN=1 (print, do not run),
#      CAMPAIGN (select: campaign dir, default $OUT/round1_$LAYOUT), PRIOR_FROM (round2: round-1 campaign dir,
#      default $OUT/round1_$LAYOUT; the golden round-1 dir also works), E2E_ALLOW_DIRTY=1 (run with modified tracked files).
# Needs the `inputs` bundle (`golden` for smoke / comparisons, `raw` for features) unpacked into this example, see REPRODUCE.md.
set -euo pipefail

MODE=${1:-}
PY=${PY:-python}
JOBS=${JOBS:-10}
LAYOUT=${LAYOUT:-residue}
DRY=${E2E_DRY_RUN:-0}
OUT=${OUT:-}

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # the example directory
E=$here
REPO=$(cd "$E/../../.." && pwd)
ISC=$E/fitting/jaxENT/_self_consistent_iso
RUN_ISO=$E/fitting/jaxENT/run_iso_recipe.py
SELECT=$E/analysis/select_iso_recipe.py
PLOT=$E/analysis/plot_iso_recipe_recovery.py

die() { echo "e2e: $*" >&2; exit 2; }
[[ $MODE =~ ^(smoke|splits|features|round1|select|round2|figures|all)$ ]] || die "usage: bash e2e.sh smoke|splits|features|round1|select|round2|figures|all"
[[ -n $OUT ]] || die "OUT (absolute output root) is required"
[[ $OUT = /* ]] || die "OUT must be an absolute path"
OUT=$(realpath -m "$OUT")
case "$OUT/" in "$REPO"/*) die "OUT must be outside the repository ($REPO)";; esac

# Results must come from committed code: refuse to run with modified tracked files (E2E_ALLOW_DIRTY=1 overrides).
# Outside a git checkout (exported or installed tree) the code hashes in the run manifests pin the code instead.
if [[ $DRY != 1 && ${E2E_ALLOW_DIRTY:-0} != 1 ]] && git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1 \
    && [[ -n $(git -C "$REPO" status --porcelain --untracked-files=no) ]]; then
  die "tracked files are modified in $REPO: commit them first, or set E2E_ALLOW_DIRTY=1"
fi

# Campaign names and flags: from the manifests (fit_phases / settings) of the four documented campaigns.
#  residue: round 1 = recipe_seqclu3_pairs_20261202 (uniform prior), round 2 = recipe_seqclu3_pairs_round2_20261205
#  pepsin : round 1 = recipe_seqclu3_pairs_pepsin_20261203, round 2 = recipe_seqclu3_pairs_pepsin_round2_20261205
#           settings.layout=pepsin, settings.normalize_sparse_map_rows=True
# Both: --s-grid-n 41 (len(settings.S_grid)), n_steps 2000 / sigmas 0.01,0.02 / seeds 0-2 / splits 0-2 are the defaults.
case $LAYOUT in
  residue)
    G1=recipe_seqclu3_pairs_20261202
    G2=recipe_seqclu3_pairs_round2_20261205
    SPLITS=$ISC/datasplits_seqclu3_pairs/sequence_cluster_stratified
    LAYOUT_FLAGS=()
    SPLIT_FLAGS=()
    ;;
  pepsin)
    G1=recipe_seqclu3_pairs_pepsin_20261203
    G2=recipe_seqclu3_pairs_pepsin_round2_20261205
    SPLITS=$ISC/datasplits_seqclu3_pairs_pepsin_groups/sequence_cluster_stratified
    LAYOUT_FLAGS=(--layout pepsin --normalize-sparse-map-rows)
    SPLIT_FLAGS=(--overlap-groups)
    ;;
  *) die "LAYOUT must be residue or pepsin" ;;
esac
S_GRID_N=41
PRIOR_RULE=ruleD_gci      # settings.prior of the round-2 manifests: pooled ruleD_gci picks

run() {   # print the command; run it unless dry-run. Executed from $OUT so nothing lands in the repo.
  printf '+'; printf ' %q' "$@"; printf '\n'
  if [[ $DRY != 1 ]]; then ( cd "$OUT" && "$@" ); fi
}

mkdir -p "$OUT"

check_bundles() {
  local need_golden=$1
  run "$PY" -I -m jaxent.examples.common.bundles verify 1_IsoValidation_OMass inputs --root "$REPO" \
    || die "inputs bundle missing: unpack it first (REPRODUCE.md)"
  GOLDEN_OK=0
  if [[ $DRY == 1 ]] || "$PY" -I -m jaxent.examples.common.bundles verify 1_IsoValidation_OMass golden --root "$REPO" >/dev/null 2>&1; then
    GOLDEN_OK=1
  fi
  [[ $need_golden != 1 || $GOLDEN_OK == 1 ]] || die "golden bundle missing: unpack it first (REPRODUCE.md)"
  if [[ $DRY != 1 && $GOLDEN_OK == 1 ]]; then echo "golden bundle: OK"; fi
}

prepare() {   # prepare <campaign dir> [extra args...]
  local c=$1; shift
  run "$PY" -I "$RUN_ISO" --phase prepare --output-dir "$c" --splits-dir "$SPLITS" --s-grid-n "$S_GRID_N" \
    "${LAYOUT_FLAGS[@]}" "$@"
}

fit_all() {   # --jobs 10 over all 1476 specs (manifest fit_phases argv)
  run "$PY" -I "$RUN_ISO" --phase fit --jobs "$JOBS" --output-dir "$1"
}

select_and_plot() {   # select_and_plot <campaign dir>
  run "$PY" -I "$SELECT" --runs "$1"   # always pass --runs: the default points at an old campaign
  run "$PY" -I "$PLOT" --runs "$1"
}

compare_picks() {   # compare_picks <new campaign> <golden campaign name>
  local new=$1 gold=$ISC/$2/_selection/picks.csv
  if [[ $DRY == 1 ]]; then echo "+ compare $new/_selection/picks.csv against $gold"; return 0; fi
  if [[ ! -f $gold ]]; then echo "WARN: no golden picks at $gold, comparison skipped"; return 0; fi
  # every selection rule but the oracle must pick the same strengths; oracle differences are listed (figure_data.yaml)
  "$PY" -I -m jaxent.examples.common.compare_picks "$new/_selection/picks.csv" "$gold" \
    --keys rule ensemble sigma seed split --except rule=oracle --same kind
}

do_smoke() {
  # Round-2 prepare from the golden round-1 picks, then one fit: iso_bi, sigma 0.01, seed 0, split 0, S index 18
  # (the golden run saved in the bundle; manifest argv: --ensembles/--sigmas/--seeds/--splits/--s-indices).
  check_bundles 1
  local c=$OUT/smoke_$LAYOUT
  [[ $DRY == 1 || ! -e $c ]] || die "$c already exists: remove it or choose another OUT"
  prepare "$c" --prior-from "$ISC/$G1" --prior-rule "$PRIOR_RULE"
  run "$PY" -I "$RUN_ISO" --phase fit --jobs 1 --output-dir "$c" \
    --ensembles iso_bi --sigmas 0.01 --seeds 0 --splits 0 --s-indices 18
  local rel=runs/iso_bi/${LAYOUT}_noise0.01_seed0/split000
  local status=0 f
  if [[ $DRY == 1 ]]; then
    echo "+ python -I -m jaxent.examples.common.compare_runs $c/$rel/*_S18_*/*_results.hdf5 $ISC/$G2/$rel/*_S18_*/*_results.hdf5"
    echo "+ python -I -m jaxent.examples.common.compare_runs $c/priors/p0_*.npy $ISC/$G2/priors/p0_*.npy   # one by one"
    return 0
  fi
  local new gold
  new=$(ls "$c/$rel"/*_S18_*/*_results.hdf5) || die "smoke fit produced no results.hdf5"
  gold=$(ls "$ISC/$G2/$rel"/*_S18_*/*_results.hdf5) || die "golden smoke run missing"
  "$PY" -I -m jaxent.examples.common.compare_runs "$new" "$gold" || status=1
  for f in "$ISC/$G2"/priors/p0_*.npy; do
    "$PY" -I -m jaxent.examples.common.compare_runs "$c/priors/$(basename "$f")" "$f" || status=1
  done
  if [[ $status == 0 ]]; then echo "SMOKE ($LAYOUT): PASS"; else echo "SMOKE ($LAYOUT): FAIL"; fi
  return $status
}

do_splits() {
  # REPRODUCE.md step 2 flags; the dfrac/segs/features inputs were not recorded: these (bundled noiseless target, iso_bi
  # feature topology) rebuild the bundled splits byte for byte, full_dataset_* and plots included.
  check_bundles 0
  local ref new
  ref=$(dirname "$SPLITS")
  new=$OUT/splits_$LAYOUT/$(basename "$ref")
  [[ $DRY == 1 || ! -e $new ]] || die "$new already exists: remove it or choose another OUT"
  run "$PY" -I "$E/fitting/jaxENT/splitdata_ISO.py" --split-types sequence_cluster_stratified --n-clusters 3 \
    --strata pairs "${SPLIT_FLAGS[@]}" --plot --dfrac-file "$ISC/target_frame_uptake/$LAYOUT/target_dfrac.dat" \
    --segs-file "$ISC/target_frame_uptake/$LAYOUT/target_segs.txt" --features-dir "$ISC/fit_features" \
    --ensemble iso_bi --output-dir "$new"
  run "$PY" -I -m jaxent.examples.common.compare_outputs "$new" "$ref"
}

do_features() {
  # REPRODUCE.md step 1: only --kint-provider jaxent was recorded; the script's fixed trajectory paths and timepoints
  # give the bundled features exactly.
  check_bundles 0
  run "$PY" -I -m jaxent.examples.common.bundles verify 1_IsoValidation_OMass raw --root "$REPO" \
    || die "raw bundle missing: unpack it first (REPRODUCE.md)"
  local new=$OUT/features
  [[ $DRY == 1 || ! -e $new ]] || die "$new already exists: remove it or choose another OUT"
  run "$PY" -I "$E/fitting/jaxENT/featurise_ISO_TRI_BI.py" --kint-provider jaxent --output-dir "$new"
  run "$PY" -I -m jaxent.examples.common.compare_outputs "$new" "$ISC/fit_features" --label FEATURES \
    --only 'features_*.npz' --only 'topology_*.json'
}

do_round1() {
  check_bundles 0
  local c=$OUT/round1_$LAYOUT
  prepare "$c"                 # uniform prior; round-1 prepare argv is not recorded, flags from manifest settings
  fit_all "$c"
}

do_select() {
  check_bundles 0
  local c=${CAMPAIGN:-$OUT/round1_$LAYOUT} gold=$G1
  [[ $(basename "$c") == round2_* ]] && gold=$G2
  [[ ${GOLDEN_NAME:-} == "" ]] || gold=$GOLDEN_NAME
  select_and_plot "$c"
  compare_picks "$c" "$gold"
}

do_round2() {
  check_bundles 0
  local c=$OUT/round2_$LAYOUT p=${PRIOR_FROM:-$OUT/round1_$LAYOUT}
  # round 2: p0 per (ensemble, sigma) = mean of the round-1 ruleD_gci picks (needs <PRIOR_FROM>/_selection/picks.csv)
  prepare "$c" --prior-from "$p" --prior-rule "$PRIOR_RULE"
  fit_all "$c"
  select_and_plot "$c"
  compare_picks "$c" "$G2"
}

do_figures() {   # FROM=golden|run, see the header
  local from=${FROM:-golden} exact=() r c
  [[ $from =~ ^(golden|run)$ ]] || die "FROM must be golden or run"
  check_bundles "$([[ $from == golden ]] && echo 1 || echo 0)"
  for r in 1 2; do
    if [[ $from == golden ]]; then c=$ISC/$([[ $r == 1 ]] && echo "$G1" || echo "$G2"); else c=$OUT/round${r}_$LAYOUT; fi
    [[ $DRY == 1 || -f $c/_selection/candidates.csv ]] || die "no selection tables in $c (run round$r and select first)"
    run "$PY" -I "$PLOT" --runs "$c" --out "$OUT/figures/round${r}_$LAYOUT"
  done
  [[ $from == golden ]] && exact=(--exact)
  run "$PY" -I -m jaxent.examples.common.compare_figure_data "$E/figure_data.yaml" --golden-root "$E" \
    --new-root "$OUT" --var "layout=$LAYOUT" "${exact[@]}"
}

case $MODE in
  smoke)  do_smoke ;;
  splits) do_splits ;;
  features) do_features ;;
  round1) do_round1 ;;
  select) do_select ;;
  round2) do_round2 ;;
  figures) do_figures ;;
  all)    do_round1; do_select; do_round2; FROM=run do_figures ;;
esac
