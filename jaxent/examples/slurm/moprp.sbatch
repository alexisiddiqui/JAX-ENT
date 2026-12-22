#!/usr/bin/env bash
#SBATCH --job-name=e2e-moprp
#SBATCH --cpus-per-task=10
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
# MoPrP chapter chain: priors, the 10,692 fits with their intermediate selections (later arms need earlier picks, so
# this is one job), narrative bars compared with the golden tables. About 13 h fits + 40 min selections at 10 cores.
source "$REPO/jaxent/examples/slurm/_env.sh"
export OUT=$OUT_ROOT/moprp
bash "$REPO/jaxent/examples/2_CrossValidation/e2e.sh" all
