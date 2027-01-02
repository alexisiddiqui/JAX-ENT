#!/usr/bin/env bash
# Submit the full end-to-end regression of the three chapter examples, then the golden check once all succeed.
#
#   PY=/path/to/venv/bin/python OUT_ROOT=/abs/scratch/e2e bash jaxent/examples/slurm/submit.sh [sbatch options...]
#
# Extra arguments go to every sbatch call (for example --account=... --partition=...). Run the smoke tests first
# (pytest jaxent/tests/e2e -m e2e_smoke). See README.md in this directory.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO=$(cd "$here/../../.." && pwd)
: "${PY:?set PY to the python of the jaxent environment}"
: "${OUT_ROOT:?set OUT_ROOT to an absolute output directory outside the repository}"
[[ $OUT_ROOT == /* ]] || { echo "OUT_ROOT must be absolute" >&2; exit 2; }
case "$(realpath -m "$OUT_ROOT")/" in "$REPO"/*) echo "OUT_ROOT must be outside the repository" >&2; exit 2;; esac
if [[ ${E2E_ALLOW_DIRTY:-0} != 1 ]] && [[ -n $(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null) ]]; then
  echo "tracked files are modified in $REPO: commit them first, or set E2E_ALLOW_DIRTY=1" >&2; exit 2
fi
export OUT_ROOT PY
mkdir -p "$OUT_ROOT/logs"
sb() { sbatch --parsable --export=ALL --chdir="$OUT_ROOT/logs" "$@"; }
t=$(sb "${@}" "$here/teaa.sbatch")
m=$(sb "${@}" "$here/moprp.sbatch")
a=$(sb "${@}" "$here/asyn.sbatch")
c=$(sb "${@}" --dependency="afterok:$t:$m:$a" "$here/check.sbatch")
echo "submitted: teaa $t (array 0-1), moprp $m, asyn $a (array 0-6), check $c (after all succeed)"
echo "logs: $OUT_ROOT/logs"
