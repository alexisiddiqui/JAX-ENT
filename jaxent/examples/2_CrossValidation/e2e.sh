#!/usr/bin/env bash
# End-to-end / regression driver for the MoPrP example (2_CrossValidation).  See REPRODUCE.md.
#
#   OUT=/abs/scratch PY=/path/to/venv/bin/python bash e2e.sh smoke|hierarchy|priors|fits|select|plot|all
#
#   smoke      prepare + pool-prior + his-prior + ONE fit (bitwise vs golden), then p1-prior / p2-prior from the
#              golden selections (npz vs golden).  Minutes.  Needs the inputs + golden bundles.
#   hierarchy  rebuild p0_hierarchy.json / state_ratios_cumulative.json from the study tier (optional bundle) in a
#              scratch tree and diff against the tracked / bundled copies.
#   priors     prepare, pool-prior, his-prior into $OUT/campaign.
#   fits       the chapter fit chain into $OUT/campaign (fit -> select -> p1-prior -> fit -> select -> p2-prior ->
#              fit -> select: later arms need the earlier selections).  ~13 h at JOBS=10 (see REPRODUCE.md).
#   select     the four selections behind the narrative bars, from the fits already in $OUT/campaign.
#   plot       narrative bars; GOLDEN=1 (default) reads the golden selection CSVs, GOLDEN=0 reads $OUT/analysis.
#   all        hierarchy (if the study tier is present), priors, fits (incl. selects), plot with GOLDEN=0.
#
# Env: PY (default python; always called with -I), OUT (required, absolute, outside the repo), JOBS (default 10),
#      GOLDEN (plot, default 1), TOL (relative tolerance of the plot csv diff, default 1e-9), E2E_DRY_RUN=1 (print only),
#      E2E_ALLOW_DIRTY=1 (run with modified tracked files).
set -euo pipefail

E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)       # .../jaxent/examples/2_CrossValidation
ROOT=$(cd "$E/../../.." && pwd -P)                         # repository root (bundles with `root: repo` unpack here)
# The study code that `prepare` cross-checks against (when the study tier is unpacked) opens data files by
# repository-root-relative path, so every command runs with cwd = repository root.
cd "$ROOT"
PYBIN=${PY:-python}
PYI=("$PYBIN" -I)
JOBS=${JOBS:-10}
GOLDEN=${GOLDEN:-1}
TOL=${TOL:-1e-9}
DRY=${E2E_DRY_RUN:-0}
STAGE=${1:-}

die() { echo "e2e.sh: $*" >&2; exit 2; }
[[ -n $STAGE ]] || die "usage: OUT=<abs dir> bash e2e.sh smoke|hierarchy|priors|fits|select|plot|all"
[[ -n ${OUT:-} ]] || die "OUT (absolute output root) is required"
[[ $OUT == /* ]] || die "OUT must be an absolute path"
OUT=$(realpath -m "$OUT")
case "$OUT/" in "$ROOT"/*|"$ROOT/") die "OUT ($OUT) is inside the repository ($ROOT); choose a scratch directory" ;; esac

# Results must come from committed code: refuse to run with modified tracked files (E2E_ALLOW_DIRTY=1 overrides).
# Outside a git checkout (exported or installed tree) the code hashes in the run manifests pin the code instead.
if [[ $DRY != 1 && ${E2E_ALLOW_DIRTY:-0} != 1 ]] && git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 \
    && [[ -n $(git -C "$ROOT" status --porcelain --untracked-files=no) ]]; then
  die "tracked files are modified in $ROOT: commit them first, or set E2E_ALLOW_DIRTY=1"
fi

RUNNER=$E/fitting/jaxENT/run_moprp_recipe_sidecars.py
SELECT=$E/analysis/select_moprp_recipe_sidecars.py
PLOT=$E/analysis/plot_moprp_narrative_bars.py
HIER=$E/data/build_moprp_p0_hierarchy.py
GOLD=$E/fitting/jaxENT/_moprp_bv_prior_20261116            # golden campaign subset (bundle `golden`)
GANA=$E/analysis                                           # golden selection dirs + narrative bars live here
CAMP=$OUT/campaign
ANA=$OUT/analysis

# Analysis directories the narrative bars read (analysis/plot_moprp_narrative_bars.py COLUMNS).
D_POOL=_moprp_pool_xa2C_20261122 D_P1=_moprp_p1_20261124 D_NOSOFT=_moprp_nosoft_20261126 D_P2=_moprp_p2_rw_20261128
D_BARS=_moprp_narrative_bars_20261130

# Arm lists (names from the runner: POOL_ARMS, POOLHIS_ARMS, P1_ARMS, NOSOFT_ARMS, P2_ARMS).
POOL=kl_hierCsoft_p0_adam0.1_cal-pool-offset-frameuptake
POOL=$POOL,${POOL}_xa2C,kl_hierCsoft_u_adam0.1_cal-pool-offset-frameuptake,kl_hierCsoft_u_adam0.1_cal-pool-offset-frameuptake_xa2C
HIS=kl_hierCsoft_p0_adam0.1_cal-poolhis-offset-frameuptake,kl_hierCsoft_u_adam0.1_cal-poolhis-offset-frameuptake
H=_cal-poolhis-offset-frameuptake
P1=kl_hierCp1soft_p0_adam0.1$H,kl_hierCp1soft_p0_adam0.1${H}_kofL2_0.01,kl_hierCp1soft_p0_adam0.1${H}_kofL2_0.1,kl_hierCp1soft_p0_adam0.1${H}_kofL2_1
NOSOFT=
for b in kl_hierC_p0_adam0.1 kl_hierC_u_adam0.1 kl_hierCp1_p0_adam0.1; do
  for k in "" _kofL2_1 _kofL2_0.1 _kofL2_0.01 _kofL2_0; do NOSOFT+=${NOSOFT:+,}$b$H$k; done
done
P2=kl_hierCp2soft_p0_adam0.1$H,kl_hierCp2_p0_adam0.1$H

# Smoke fit (isolated_smoke_all.sh; manifest fit_phases[32] 2026-11-23: --limit 1 --jobs 1 on this arm).
SM_ARM=kl_hierCsoft_p0_adam0.1_cal-poolhis-offset-frameuptake
SM_RUN=MoPrP_frame_uptake_AF2_MSAss_sigMSE_${SM_ARM}_blocks_split000_S00_0.0003162
SM_REL=runs/AF2_MSAss/$SM_ARM/split000/$SM_RUN/${SM_RUN}_results.hdf5

run() { printf '+ %s\n' "$*"; [[ $DRY == 1 ]] || "$@"; }
step() { printf '\n== %s\n' "$*"; }
verify_tier() { run "${PYI[@]}" -m jaxent.examples.common.bundles verify 2_CrossValidation "$1" --root "$ROOT"; }

# ----------------------------------------------------------------------------------------- python comparators
cmp_bv_priors() {   # new golden : equal as data on the shared prior entries, ignoring keys named "source"
  printf '+ compare bv_priors %s vs %s (ignoring "source")\n' "$1" "$2"; [[ $DRY == 1 ]] && return 0
  "${PYI[@]}" - "$1" "$2" <<'PYEOF'
import json, sys
n, g = (json.load(open(p)) for p in sys.argv[1:3])
strip = lambda o: {k: strip(v) for k, v in o.items() if k != "source"} if isinstance(o, dict) else (
    [strip(x) for x in o] if isinstance(o, list) else o)
need = {"cal-ens-offset", "cal-single-offset", "cal-pool-offset", "cal-poolhis-offset"}
# priors not built in this run (poolall*: separate phases, not in the chapter) are empty placeholders in the new file
common = sorted(k for k in set(n["priors"]) & set(g["priors"]) if n["priors"][k])
bad = [k for k in common if strip(n["priors"][k]) != strip(g["priors"][k])]
if bad or not need <= set(common) or n["bv_default"] != g["bv_default"]:
    sys.exit(f"bv_priors MISMATCH: differing {bad}, missing {sorted(need - set(common))}")
print(f"bv_priors OK: {len(common)} entries identical ({', '.join(common)})")
PYEOF
}
cmp_npz() {         # new_dir golden_dir : every golden *.npz present and array-equal
  printf '+ compare npz %s vs %s\n' "$1" "$2"; [[ $DRY == 1 ]] && return 0
  "${PYI[@]}" - "$1" "$2" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
new, gold = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(gold.glob("*.npz")); bad = []
for f in files:
    a, b = np.load(new / f.name), np.load(f)
    if sorted(a.files) != sorted(b.files) or not all(np.array_equal(a[k], b[k]) for k in b.files):
        d = max((float(np.abs(a[k] - b[k]).max()) for k in b.files if k in a.files and a[k].shape == b[k].shape), default=-1)
        bad.append((f.name, d))
if bad or not files:
    sys.exit(f"npz MISMATCH in {new}: {bad or 'no golden files'}")
print(f"npz OK: {new.name}: {len(files)} arrays files identical")
PYEOF
}
cmp_csv() {         # new golden : same shape/columns, strings equal, numbers within TOL (relative)
  printf '+ compare csv %s vs %s (rtol %s)\n' "$1" "$2" "$TOL"; [[ $DRY == 1 ]] && return 0
  "${PYI[@]}" - "$1" "$2" "$TOL" <<'PYEOF'
import sys
import numpy as np, pandas as pd
a, b, tol = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), float(sys.argv[3])
if list(a.columns) != list(b.columns) or a.shape != b.shape:
    sys.exit(f"csv MISMATCH shape/columns {a.shape} vs {b.shape}")
bad = [c for c in b.columns if not (np.allclose(a[c], b[c], rtol=tol, atol=tol, equal_nan=True)
       if pd.api.types.is_numeric_dtype(b[c]) else a[c].astype(str).equals(b[c].astype(str)))]
if bad:
    sys.exit(f"csv MISMATCH in columns {bad}")
print(f"csv OK: {sys.argv[1].rsplit('/', 1)[-1]} ({a.shape[0]} rows x {a.shape[1]} cols)")
PYEOF
}
cmp_hier() {        # built_tree tracked_dir cumulative_built cumulative_ref
  printf '+ diff rebuilt p0 hierarchy %s vs %s (ignoring built_utc)\n' "$1" "$2"; [[ $DRY == 1 ]] && return 0
  "${PYI[@]}" - "$@" <<'PYEOF'
import json, sys
from pathlib import Path
new, ref, cnew, cref = map(Path, sys.argv[1:5])
bad = []
for f in sorted(ref.rglob("*")):
    if not f.is_file():
        continue
    g = new / f.relative_to(ref)
    if not g.is_file():
        bad.append(f"missing {f.relative_to(ref)}")
    elif f.name == "p0_hierarchy.json":
        a, b = json.loads(g.read_text()), json.loads(f.read_text())
        a.pop("built_utc", None); b.pop("built_utc", None)
        if a != b:
            bad.append(f"{f.name} differs: " + ", ".join(k for k in b if a.get(k) != b[k]))
    elif g.read_bytes() != f.read_bytes():
        bad.append(f"differs {f.relative_to(ref)}")
if json.loads(cnew.read_text()) != json.loads(cref.read_text()):
    bad.append("state_ratios_cumulative.json differs")
if bad:
    sys.exit("hierarchy MISMATCH: " + "; ".join(bad))
print("hierarchy OK: p0_hierarchy.json (ex built_utc), logp0/indicators txt and state_ratios_cumulative.json identical")
PYEOF
}

# ----------------------------------------------------------------------------------------- stages
do_priors() {       # $1 = campaign dir
  local c=$1
  # Phases and flags: manifest fit_phases do not record the prior phases; flags inferred from the runner (argparse
  # --phase/--prior) and its docstring dates: pool-prior 2026-11-22, his-prior 2026-11-23.  Inferred commands reproduce
  # the golden bv_priors.json (cmp_bv_priors).
  run "${PYI[@]}" "$RUNNER" --phase prepare --output-dir "$c"
  run "${PYI[@]}" "$RUNNER" --phase pool-prior --prior cal-pool-offset --output-dir "$c"
  run "${PYI[@]}" "$RUNNER" --phase his-prior --prior cal-poolhis-offset --output-dir "$c"
}

do_smoke() {
  step "smoke: verify bundles"; verify_tier inputs; verify_tier golden
  local s=$OUT/smoke
  step "smoke: prepare + pool-prior + his-prior"; do_priors "$s"
  step "smoke: one fit (AF2_MSAss, $SM_ARM, split 0, S index 0)"
  # manifest fit_phases[32] (2026-11-23): --arms <arm> --ensembles AF2_MSAss --splits 0 --limit 1 --jobs 1
  run "${PYI[@]}" "$RUNNER" --phase fit --output-dir "$s" --arms "$SM_ARM" --ensembles AF2_MSAss --splits 0 --limit 1 --jobs 1
  step "smoke: compare bv_priors and the fit with golden"
  cmp_bv_priors "$s/bv_priors.json" "$GOLD/bv_priors.json"
  run "${PYI[@]}" -m jaxent.examples.common.compare_runs "$s/$SM_REL" "$GOLD/$SM_REL"
  step "smoke: p1-prior / p2-prior from the golden selections"
  # The prior phases read the rule-D final-state histories named by the selection CSV; the golden bundle ships those
  # 21 histories (-n: do not overwrite the fit just compared).
  run mkdir -p "$s/runs"
  run cp -rn "$GOLD/runs/." "$s/runs/"
  # manifest p0_added hierC_p1 / hierC_p2; selections 2026-11-22 (pool_xa2C) and 2026-11-24 (p1); argv not recorded.
  run "${PYI[@]}" "$RUNNER" --phase p1-prior --output-dir "$s" --selection "$GANA/$D_POOL/selection.csv"
  run "${PYI[@]}" "$RUNNER" --phase p2-prior --output-dir "$s" --selection "$GANA/$D_P1/selection.csv"
  cmp_npz "$s/p0/hierC_p1" "$GOLD/p0/hierC_p1"
  cmp_npz "$s/p0/hierC_p2" "$GOLD/p0/hierC_p2"
  echo "SMOKE PASSED"
}

do_hierarchy() {
  step "hierarchy: rebuild p0_hierarchy.json from the study tier (cwd must be a repository root)"
  verify_tier inputs; verify_tier study
  # build_moprp_p0_hierarchy.py writes next to itself and reads artifacts/ relative to cwd.  Run a copy in a scratch
  # mini-tree so the repository's tracked files are never touched.
  local t=$OUT/hierarchy/tree ex=jaxent/examples/2_CrossValidation
  run mkdir -p "$t/$ex/data" "$t/$ex/analysis"
  run cp "$HIER" "$t/$ex/data/"
  run cp "$E/config.yaml" "$t/$ex/"
  run cp "$E/analysis/state_ratios.json" "$t/$ex/analysis/"
  run ln -sfn "$ROOT/artifacts" "$t/artifacts"
  run ln -sfn "$E/data/_MoPrP" "$t/$ex/data/_MoPrP"        # study d0_common reads moprp.* by cwd-relative path
  run ln -sfn "$E/analysis/_MoPrP_analysis_clusters_feature_spec_AF2_test" "$t/$ex/analysis/_MoPrP_analysis_clusters_feature_spec_AF2_test"
  if [[ $DRY == 1 ]]; then echo "+ (cd $t && ${PYI[*]} $ex/data/build_moprp_p0_hierarchy.py)"
  else (cd "$t" && "${PYI[@]}" "$ex/data/build_moprp_p0_hierarchy.py" | tee "$OUT/hierarchy/build.log"); fi
  cmp_hier "$t/$ex/data/MoPrP_recipe_inputs/p0_hierarchy" "$E/data/MoPrP_recipe_inputs/p0_hierarchy" \
           "$t/$ex/analysis/state_ratios_cumulative.json" "$E/analysis/state_ratios_cumulative.json"
  echo "HIERARCHY PASSED"
}

fit() {             # arms [extra runner args]; fit_phases flags: --jobs 10 (all chapter phases)
  run "${PYI[@]}" "$RUNNER" --phase fit --output-dir "$CAMP" --arms "$1" --jobs "$JOBS" "${@:2}"
}
sel() {             # dir arms [extra]; select argv was NOT recorded: --campaign/--output-dir/--arms inferred from the
                    # candidate arms of each selection.csv, blocks folds (script default); wall 150-1800 s each.
  run "${PYI[@]}" "$SELECT" --campaign "$CAMP" --output-dir "$ANA/$1" --split-type blocks --arms "$2" "${@:3}"
}

do_fits() {
  step "fits: chapter chain into $CAMP (needs priors)"
  [[ $DRY == 1 || -f $CAMP/manifest.json ]] || die "run 'priors' first (no $CAMP/manifest.json)"
  # 1. fit_phases[31] 2026-11-22: pool arms (p0 / uniform start, with and without 60-74 + 68-75)
  fit "$POOL"
  # 2. fit_phases[33] 2026-11-23: His-region correction arms (all 14 peptides)
  fit "$HIS"
  # 3. selection of the pool arms (rule D 'final' picks) -> p1 = fold mean of kl_hierCsoft_u..._cal-pool-offset_xa2C picks
  sel "$D_POOL" "$POOL" --score-exclude xa2C
  run "${PYI[@]}" "$RUNNER" --phase p1-prior --output-dir "$CAMP" --selection "$ANA/$D_POOL/selection.csv"
  # 4. fit_phases[40] 2026-11-24: p1-start soft arms (+ online offsets kofL2)
  fit "$P1"
  # 5. fit_phases[42,43] 2026-11-25/26: restraint-off ("uptake only") grid from p0 / uniform / p1 starts
  fit "$NOSOFT"
  sel "$D_P1" "$P1"
  sel "$D_NOSOFT" "$NOSOFT"
  # 6. p2 = fold mean of the p1 soft arm picks; fit_phases[45] 2026-11-28 (explicit --split-type blocks)
  run "${PYI[@]}" "$RUNNER" --phase p2-prior --output-dir "$CAMP" --selection "$ANA/$D_P1/selection.csv"
  fit "$P2" --split-type blocks
  sel "$D_P2" "$P2"
}

do_select() {
  step "select: four selections behind the narrative bars"
  sel "$D_POOL" "$POOL" --score-exclude xa2C
  sel "$D_P1" "$P1"
  sel "$D_NOSOFT" "$NOSOFT"
  sel "$D_P2" "$P2"
}

do_plot() {
  step "plot: narrative bars (GOLDEN=$GOLD_SRC_LABEL)"
  verify_tier inputs; verify_tier golden      # golden also supplies the csv references
  local src=$ANA st=$OUT/plot/stage/analysis d
  [[ $GOLDEN == 1 ]] && src=$GANA
  # plot_moprp_narrative_bars.py reads <its own dir>/<analysis dir>/selection.csv: run a copy in a scratch layout.
  run mkdir -p "$st"
  run cp "$PLOT" "$st/"
  for d in $D_POOL $D_P1 $D_NOSOFT $D_P2; do
    run mkdir -p "$st/$d"; run cp "$src/$d/selection.csv" "$st/$d/"
  done
  run "${PYI[@]}" "$st/plot_moprp_narrative_bars.py" --output-dir "$OUT/plot/$D_BARS"
  cmp_csv "$OUT/plot/$D_BARS/narrative_folds.csv" "$GANA/$D_BARS/narrative_folds.csv"
  cmp_csv "$OUT/plot/$D_BARS/narrative_summary.csv" "$GANA/$D_BARS/narrative_summary.csv"
  echo "PLOT PASSED"
}
GOLD_SRC_LABEL=$GOLDEN

case $STAGE in
  smoke)     do_smoke ;;
  hierarchy) do_hierarchy ;;
  priors)    verify_tier inputs; do_priors "$CAMP" ;;
  fits)      verify_tier inputs; do_fits ;;
  select)    verify_tier inputs; do_select ;;
  plot)      do_plot ;;
  all)       verify_tier inputs
             if [[ -d $ROOT/artifacts/recovery_gulf_20261103 || $DRY == 1 ]]; then do_hierarchy
             else echo "study tier not unpacked: skipping hierarchy (tracked p0_hierarchy.json is used)"; fi
             do_priors "$CAMP"; do_fits; GOLDEN=0; GOLD_SRC_LABEL=0; do_plot ;;
  *)         die "unknown stage '$STAGE'" ;;
esac
