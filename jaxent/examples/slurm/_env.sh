# Shared setup of the SLURM jobs (sourced). Needs REPO, PY and OUT_ROOT, exported by submit.sh.
set -euo pipefail
: "${REPO:?REPO (repository checkout) is not set: submit with submit.sh}"
: "${PY:?PY (python of the jaxent environment) is not set}"
: "${OUT_ROOT:?OUT_ROOT (absolute output root, outside the repository) is not set}"
export PY
export JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-10}}
echo "host $(hostname)  job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+ task $SLURM_ARRAY_TASK_ID}  JOBS=$JOBS  $(date -Is)"
git -C "$REPO" log -1 --format='code: %H %cs' 2>/dev/null || echo "code: not a git checkout"
