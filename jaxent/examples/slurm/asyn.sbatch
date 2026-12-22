#!/usr/bin/env bash
#SBATCH --job-name=e2e-asyn
#SBATCH --array=0-6
#SBATCH --cpus-per-task=10
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out
# alpha-synuclein offset71 campaigns, one array task per ensemble: stage 1 + 4 conditions x 12 strengths x 3 splits,
# then selection, picks compared with the golden ones. 10-45 min per ensemble at 10 cores (campaign_records/*.out).
# The figures stage is not run: it needs the raw trajectories, which are not bundled.
source "$REPO/jaxent/examples/slurm/_env.sh"
ALL=(shaw tris1.0us control1.0us tris0.5us control0.5us tris0.25us control0.25us)
export ENSEMBLES=${ALL[$SLURM_ARRAY_TASK_ID]}
export OUT=$OUT_ROOT/asyn
E2E=$REPO/jaxent/examples/4_aSyn/e2e.sh
bash "$E2E" campaign
bash "$E2E" select
