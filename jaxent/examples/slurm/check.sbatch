#!/usr/bin/env bash
#SBATCH --job-name=e2e-check
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# After the campaigns: recompute every selection from the fits and compare it with the golden tables.
source "$REPO/jaxent/examples/slurm/_env.sh"
cd "$REPO"
E2E_FULL_STRICT=1 E2E_FULL_OUT=$OUT_ROOT "$PY" -m pytest jaxent/tests/e2e -m e2e_full -v -p no:cacheprovider
