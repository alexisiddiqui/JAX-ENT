#!/usr/bin/env bash
#SBATCH --job-name=e2e-teaa
#SBATCH --array=0-1
#SBATCH --cpus-per-task=10
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.out
# TeaA full chain, one array task per layout: round 1 (1,476 fits), selection, round 2 from the round-1 picks,
# selection, picks compared with the golden ones. About 3 h per round at 10 cores (REPRODUCE.md).
source "$REPO/jaxent/examples/slurm/_env.sh"
LAYOUTS=(residue pepsin)
export LAYOUT=${LAYOUTS[$SLURM_ARRAY_TASK_ID]}
export OUT=$OUT_ROOT/teaa_$LAYOUT
bash "$REPO/jaxent/examples/1_IsoValidation_OMass/e2e.sh" all
