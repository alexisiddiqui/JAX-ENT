#!/usr/bin/env bash
# End-to-end reproduction of the alpha-synuclein "offset71" campaigns from the data bundles (see REPRODUCE.md).
#
#   OUT=/abs/path/outside/repo PY=/path/to/venv/bin/python bash e2e.sh smoke|splits|features|stage1|campaign|select|figures|all
#
#   splits        rebuild the seqclu3_strat_segment_noNtip splits of all four conditions into $OUT/splits and compare
#                 with the bundled splits (exact; the plot is not checked). The precision files are copied, not rebuilt.
#   features      rebuild the BV features of $ENSEMBLES from the raw bundle into $OUT/features: Tris/Control 1.0, 0.5 and
#                 0.25 us trajectories joined and cut from the replicates (data/assemble_md_trajectories.py), then
#                 jaxent-featurise; compare with the inputs bundle (exact). ~40 min for all seven, ~4 GB of trajectories
#                 in $OUT/features/trajectories while it runs (removed when every ensemble matches).
#   PY            python used for everything, always called with -I (default: python)
#   OUT           required, absolute output root, must be outside the repository checkout
#   JOBS          parallel stage-2 jobs per campaign (default 10; campaign script: --jobs 10)
#   ENSEMBLES     space-separated subset of: shaw tris1.0us control1.0us tris0.5us control0.5us tris0.25us control0.25us
#   E2E_DRY_RUN=1 print every command, run nothing
#   E2E_ALLOW_DIRTY=1 run even with modified tracked files (refused by default)
#   FROM          figures: golden (default; from the golden selections, identical numbers) or run (from $OUT)
#
# Expects `inputs` and `golden` (features: `inputs` and `raw`) unpacked into the example directory first (REPRODUCE.md, "Data").
# Flag sources: fitting/campaign_records/_campaign_offset71_20261208.sh (campaign), _release_snapshot_20261221/isolated_smoke_all.sh
# (smoke), fitting/campaign_records/_plot_offset_20261207.sh and the docstrings of analysis/composite_*_aSyn.py (figures).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$HERE                                   # jaxent/examples/4_aSyn
REPO=$(cd "$E/../../.." && pwd)           # directory holding jaxent/
PYBIN=${PY:-python}
PYI=("$PYBIN" -I)
JOBS=${JOBS:-10}
DRY=${E2E_DRY_RUN:-0}
MODE=${1:-}
ALL_ENS="shaw tris1.0us control1.0us tris0.5us control0.5us tris0.25us control0.25us"
ENSEMBLES=${ENSEMBLES:-$ALL_ENS}
CONDITIONS=Tris_only,Extracellular,Intracellular,Lysosomal
SPLIT=seqclu3_strat_segment_noNtip
D=$E/data/_aSyn
F=$E/fitting
STAMP=20261208                            # date suffix of the golden campaign directories

die() { echo "e2e: $*" >&2; exit 2; }
run() { printf '+'; printf ' %q' "$@"; echo; if [ "$DRY" != 1 ]; then "$@"; fi; }
step() { echo; echo "=== $* $(date +%T)"; }

case $MODE in smoke|splits|features|stage1|campaign|select|figures|all) ;; *) die "usage: bash e2e.sh smoke|splits|features|stage1|campaign|select|figures|all";; esac
[ -n "${OUT:-}" ] || die "OUT (absolute output root) is required"
case $OUT in /*) ;; *) die "OUT must be absolute: $OUT";; esac
OUT_REAL=$(realpath -m "$OUT")
case $OUT_REAL/ in "$REPO"/*) die "OUT must be outside the repository ($REPO)";; esac
for n in $ENSEMBLES; do case " $ALL_ENS " in *" $n "*) ;; *) die "unknown ensemble $n";; esac; done

# Results must come from committed code: refuse to run with modified tracked files (E2E_ALLOW_DIRTY=1 overrides).
# Outside a git checkout (exported or installed tree) the code hashes in the run manifests pin the code instead.
if [[ $DRY != 1 && ${E2E_ALLOW_DIRTY:-0} != 1 ]] && git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1 \
    && [[ -n $(git -C "$REPO" status --porcelain --untracked-files=no) ]]; then
  die "tracked files are modified in $REPO: commit them first, or set E2E_ALLOW_DIRTY=1"
fi

# ensemble -> feature dir: as the ENS array of _campaign_offset71_20261208.sh
feat_dir() {
  case $1 in
    shaw)          echo "$D/shaw_MD/features";;
    tris1.0us)     echo "$D/tris_MD/features";;
    control1.0us)  echo "$D/control_MD/features";;
    tris0.5us)     echo "$D/tris_MD/features_0.5us";;
    control0.5us)  echo "$D/control_MD/features_0.5us";;
    tris0.25us)    echo "$D/tris_MD/features_0.25us";;
    control0.25us) echo "$D/control_MD/features_0.25us";;
  esac
}
campaign_dir() { echo "$OUT_REAL/_resPF_offset71_seqclu3_$1_SigmaMSE_2000"; }
golden_dir()   { echo "$F/_resPF_offset71_seqclu3_$1_SigmaMSE_2000_$STAMP"; }

# --- bundles: inputs for everything, golden for every comparison (features: raw instead)
step "verify bundles"
TIERS="inputs golden"; [ "$MODE" = features ] && TIERS="inputs raw"
for tier in $TIERS; do run "${PYI[@]}" -m jaxent.examples.common.bundles verify 4_aSyn $tier --root "$REPO"; done
[ "$DRY" = 1 ] || mkdir -p "$OUT_REAL"

cmp_json() {   # JSON data equality (key order and formatting ignored)
  [ "$DRY" = 1 ] && { echo "+ compare JSON $1 == $2"; return 0; }
  "${PYI[@]}" - "$1" "$2" <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
print("JSON IDENTICAL" if a == b else "JSON DIFFERS", sys.argv[1]); sys.exit(0 if a == b else 1)
PYEOF
}

stage1_one() {   # $1 ensemble, $2 output dir. Flags from run_two_stage run_scale_campaign: --approach offset --anchor 71-76
  run "${PYI[@]}" "$F/calibrate_bv_scale_aSyn.py" --out "$2" --approach offset --anchor 71-76 \
      --features-dir "$(feat_dir "$1")"
  cmp_json "$2/fixed_bv_params.json" "$(golden_dir "$1")_stage1/fixed_bv_params.json"
}

do_smoke() {
  step "smoke: stage 1 shaw + single stage-2 fit (shaw / Tris_only / split 000 / maxent 1.0)"
  stage1_one shaw "$OUT_REAL/smoke/shaw_stage1"
  # exact command of isolated_smoke_all.sh (aSyn part); defaults of run_two_stage COMMON/SCALE_OPTIONS spelled out
  run "${PYI[@]}" "$F/optimise_aSyn_conditions_BV.py" --condition Tris_only --maxent-values 1.0 \
      --n-steps 2000 --fixed-bv-params "$OUT_REAL/smoke/shaw_stage1/fixed_bv_params.json" \
      --output-dir "$OUT_REAL/smoke/out_asyn" \
      --regulariser reverseKL --inner-step-size 0.1 --frame-step-decay-final 0.01 --bvreg-range 0,0 --n-replicates 1 --loss-function SigmaMSE \
      --bv-reg-function L1 --split-types $SPLIT --initial-steps 0 --initial-learning-rate 1.0 \
      --learning-rate 1.0 --ema-alpha 0.5 --forward-model-scaling 1000.0 --model-parameters-lr-scale 1.0 \
      --precision-name precision_measured.npz --features-dir "$(feat_dir shaw)"
  local r=Tris_only_SigmaMSE_${SPLIT}_split000_maxent1.0_bvreg0.0_bvregfnL1_results.hdf5
  run "${PYI[@]}" -m jaxent.examples.common.compare_runs "$OUT_REAL/smoke/out_asyn/$SPLIT/$r" \
      "$(golden_dir shaw)/$SPLIT/$r"
  step "smoke: stage 1 tris0.25us"
  stage1_one tris0.25us "$OUT_REAL/smoke/tris0.25us_stage1"
  echo "SMOKE PASSED"
}

do_splits() {
  # command of the make_stratified_segment_splits_aSyn.py docstring. The precision files are not split outputs: the
  # script copies them from --precision-from, here the bundled copies next to the reference splits.
  local s=$OUT_REAL/splits c failed=0
  [ "$DRY" = 1 ] || [ ! -e "$s" ] || die "$s already exists: remove it or choose another OUT"
  step "splits: rebuild $SPLIT"
  run "${PYI[@]}" "$F/make_stratified_segment_splits_aSyn.py" --n-clusters 3 --name $SPLIT \
      --out-root "$s" --precision-root "$F/_datasplits" --precision-from $SPLIT
  for c in ${CONDITIONS//,/ }; do
    step "splits: $c against the bundle"
    run "${PYI[@]}" -m jaxent.examples.common.compare_outputs "$s/$c/$SPLIT" "$F/_datasplits/$c/$SPLIT" || failed=1
  done
  return $failed
}

do_features() {
  # jaxent-featurise flags of data/featurise_benchmark.sh (Shaw-MD: the same, combine_shaw_trajectories.py docstring);
  # topologies: tris md_mol_center_coil.pdb, control md_with_chain.pdb (md.gro order), shaw shaw_top.pdb
  local s=$OUT_REAL/features t n c x top rel failed=0
  t=$s/trajectories
  [ "$DRY" = 1 ] || [ ! -e "$s" ] || die "$s already exists: remove it or choose another OUT"
  for c in tris control; do
    case " $ENSEMBLES " in *" $c"*) ;; *) continue;; esac
    step "features: join and cut the $c replicates"
    run "${PYI[@]}" "$E/data/assemble_md_trajectories.py" --condition $c --out-dir "$t"
  done
  for n in $ENSEMBLES; do
    case $n in   # 1.0us = the joined replicates, 0.5us / 0.25us = their prefixes
      shaw)          top=$D/shaw_MD/shaw_top.pdb;             x=$D/shaw_MD/shaw_all_combined.xtc;;
      tris1.0us)     top=$D/tris_MD/md_mol_center_coil.pdb;   x=$t/tris_all_combined.xtc;;
      control1.0us)  top=$D/control_MD/md_with_chain.pdb;     x=$t/control_all_combined.xtc;;
      tris*)         top=$D/tris_MD/md_mol_center_coil.pdb;   x=$t/tris_all_combined_${n#tris}.xtc;;
      control*)      top=$D/control_MD/md_with_chain.pdb;     x=$t/control_all_combined_${n#control}.xtc;;
    esac
    rel=$(feat_dir "$n"); rel=${rel#"$D"/}
    step "features: $n"
    run "${PYI[@]}" -m jaxent.cli.featurise --top_path "$top" --trajectory_path "$x" --output_dir "$s/$rel" \
        --name "$n" bv --switch --peptide_trim 0
    run "${PYI[@]}" -m jaxent.examples.common.compare_outputs "$s/$rel" "$(feat_dir "$n")" --label FEATURES \
        --only features.npz --only topology.json || failed=1
  done
  if [ "$failed" = 0 ] && [ "$DRY" != 1 ]; then rm -rf "$t"; fi
  return $failed
}

do_stage1() {
  for n in $ENSEMBLES; do step "stage 1 $n"; stage1_one "$n" "$OUT_REAL/stage1/$n"; done
}

do_campaign() {
  local failed=0
  for name in $ENSEMBLES; do
    local out; out=$(campaign_dir "$name")
    if [ "$DRY" != 1 ] && grep -q SCALE_CAMPAIGN_DONE "${out}.campaign.log" 2>/dev/null; then   # re-runnable, as the original
      echo "=== $name already done"; continue
    fi
    step "campaign $name"
    # flags verbatim from _campaign_offset71_20261208.sh; 4 conditions x 12 strengths x 3 splits, 2000 steps.
    # run_two_stage also runs stage 1 (-> ${out}_stage1) and select_asyn_residue_pf.py at the end.
    if [ "$DRY" = 1 ]; then
      run "${PYI[@]}" "$F/run_two_stage_BV_aSyn_conditions.py" --stage1 scale20-80 --bv-approach offset --anchor 71-76 \
          --loss SigmaMSE --precision-name precision_measured.npz --split-type $SPLIT \
          --features-dir "$(feat_dir "$name")" --n-steps 2000 --jobs "$JOBS" --out "$out"
    elif ! "${PYI[@]}" "$F/run_two_stage_BV_aSyn_conditions.py" --stage1 scale20-80 --bv-approach offset --anchor 71-76 \
          --loss SigmaMSE --precision-name precision_measured.npz --split-type $SPLIT \
          --features-dir "$(feat_dir "$name")" --n-steps 2000 --jobs "$JOBS" --out "$out" > "${out}.campaign.log" 2>&1; then
      echo "=== $name FAILED (see ${out}.campaign.log)"; failed=1
    fi
  done
  return $failed
}

cmp_picks() {   # $1 new picks.csv, $2 golden picks.csv: every rule must pick the same strengths, with the same flags
  run "${PYI[@]}" -m jaxent.examples.common.compare_picks "$1" "$2" --keys rule condition split --same kind gci_code gci_code_ens
}

do_select() {
  # run_two_stage already ends with this call (same flags); re-run it by hand on existing fits. The script defaults
  # (--split-type sequence_cluster, --loss MSE, Tris-MD features, --stage1 required) are wrong for this campaign.
  local failed=0
  for name in $ENSEMBLES; do
    local out; out=$(campaign_dir "$name")
    step "select $name"
    run "${PYI[@]}" "$E/analysis/select_asyn_residue_pf.py" --runs "$out" --stage1 "${out}_stage1" \
        --conditions $CONDITIONS --split-type $SPLIT --loss SigmaMSE --features-dir "$(feat_dir "$name")"
    cmp_picks "$out/_selection/picks.csv" "$(golden_dir "$name")/_selection/picks.csv" || failed=1
  done
  return $failed
}

do_figures() {
  # Regenerate the chapter figures and compare their plotted numbers with golden_figure_data/ (figure_data.yaml).
  # FROM=golden (default): from the golden selections, numbers must be identical; FROM=run: from this run's campaigns
  # ($OUT), within the figure tolerances. Needs the `figures` bundle (shape-space and cluster files, reference PDBs);
  # the raw trajectories are not read. Everything is written under $OUT/figures: the golden runs are only read,
  # through a fit root of symlinks named as the figure scripts expect.
  local from=${FROM:-golden}
  case $from in golden|run) ;; *) die "FROM must be golden or run";; esac
  run "${PYI[@]}" -m jaxent.examples.common.bundles verify 4_aSyn figures --root "$REPO"
  local fig=$OUT_REAL/figures root=$OUT_REAL/figures/_fitroot DA=$E/data
  for name in $ENSEMBLES; do
    local src cl mf
    if [ "$from" = golden ]; then src=$(golden_dir "$name"); else src=$(campaign_dir "$name"); fi
    [ "$DRY" = 1 ] || [ -f "$src/_selection/picks.csv" ] || die "no selection in $src (run campaign and select first)"
    local sel=$root/_resPF_offset71_seqclu3_${name}_SigmaMSE_2000_$STAMP/_selection
    run mkdir -p "$sel/_extracted/plots_feature_distributions_styled"
    run ln -sfn "$src/_selection/picks.csv" "$sel/picks.csv"
    for rule in ruleD_gci ruleD_gci_ens val_mse_min val_sigma_mse_min; do
      run ln -sfn "$src/_selection/_extracted/$rule" "$sel/_extracted/$rule"
    done
    # cluster dir and ddF frame threshold per ensemble: fitting/campaign_records/_plot_offset_20261207.sh
    case $name in
      shaw)          cl=$DA/_cluster_inertia_shaw;           mf=4;;
      tris1.0us)     cl=$DA/_cluster_inertia;                mf=50;;
      tris0.5us)     cl=$DA/_cluster_inertia_tris_0.5us;     mf=100;;
      tris0.25us)    cl=$DA/_cluster_inertia_tris_0.25us;    mf=100;;
      control1.0us)  cl=$DA/_cluster_inertia_control;        mf=50;;
      control0.5us)  cl=$DA/_cluster_inertia_control_0.5us;  mf=100;;
      control0.25us) cl=$DA/_cluster_inertia_control_0.25us; mf=100;;
    esac
    step "figure: free-energy plots $name"
    # The campaign record also passes --top-pdb/--traj-xtc/--ctail-rg-npy/--macro-cluster-labels-npy; the free_energy
    # plots read none of them (trajectory analysis is skipped), so they are left out here.
    run "${PYI[@]}" "$E/analysis/plot_feature_distributions_aSyn_conditions.py" --absolute-paths \
        --extracted-dir "$sel/_extracted" --output-dir "$sel/_extracted/plots_feature_distributions_styled" \
        --plots free_energy --feature-npz "$(feat_dir "$name")/features.npz" \
        --topology-json "$(feat_dir "$name")/topology.json" --cluster-labels-npy "$cl/cluster_labels.npy" \
        --shape-axes-npy "$cl/shape_axes.npy" --ddf-min-frames "$mf" \
        --metrics ruleD_gci ruleD_gci_ens val_mse_min val_sigma_mse_min
  done
  if [ "$ENSEMBLES" = "$ALL_ENS" ]; then
    step "figure: truncation populations"
    run "${PYI[@]}" "$E/analysis/compare_md_truncations_aSyn.py" --bv-approach offset71 --fit-root "$root" --out "$fig/md_truncations"
    for ens in tris-offset71 control-offset71 shaw-offset71; do
      step "figure: standard composite $ens"
      run "${PYI[@]}" "$E/analysis/composite_tris_md_standard_aSyn.py" --ensemble $ens --fit-root "$root" --out "$fig/standard_$ens"
    done
    step "figure: fig 6 truncation composite"
    run "${PYI[@]}" "$E/analysis/composite_fig6_truncations_aSyn.py" --bv-approach offset71 --fit-root "$root" --out "$fig/fig6"
  else
    echo "composites skipped: they need all seven ensembles (ENSEMBLES=$ENSEMBLES)"
  fi
  step "figure data against golden"
  local exact=(); [ "$from" = golden ] && exact=(--exact)
  local only=(); [ "$ENSEMBLES" = "$ALL_ENS" ] || only=(--only $(for n in $ENSEMBLES; do echo "free_energy_$n"; done))
  run "${PYI[@]}" -m jaxent.examples.common.compare_figure_data "$E/figure_data.yaml" --golden-root "$E" \
      --new-root "$fig" "${exact[@]}" "${only[@]}"
}

case $MODE in
  smoke)    do_smoke;;
  splits)   do_splits;;
  features) do_features;;
  stage1)   do_stage1;;
  campaign) do_campaign;;
  select)   do_select;;
  figures)  do_figures;;
  all)      do_smoke; do_stage1; do_campaign; do_select; FROM=run do_figures;;
esac
echo; echo "e2e $MODE: OK"
