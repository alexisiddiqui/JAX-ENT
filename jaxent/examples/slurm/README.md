# Full end-to-end regression on SLURM

Runs the complete thesis-chapter campaigns of the three examples and checks them against the golden bundles. Run the
local smoke tests first (`pytest jaxent/tests/e2e -m e2e_smoke`, minutes); this is the long version.

```bash
# on the cluster, in a repository checkout with the inputs + golden bundles unpacked (jaxent/examples/README.md)
PY=/path/to/venv/bin/python OUT_ROOT=/abs/scratch/e2e \
  bash jaxent/examples/slurm/submit.sh --account=<account> --partition=<partition>
```

`submit.sh` refuses to submit from a checkout with modified tracked files (`E2E_ALLOW_DIRTY=1` overrides), then
submits:

| Job | What | Output | Requested |
|---|---|---|---|
| `teaa.sbatch` | array 0-1 (residue, pepsin): round 1, selection, round 2, selection | `$OUT_ROOT/teaa_<layout>` | 10 cores, 12 h |
| `moprp.sbatch` | the chapter chain: priors, fits and intermediate selections, narrative bars | `$OUT_ROOT/moprp` | 10 cores, 24 h |
| `asyn.sbatch` | array 0-6, one per ensemble: offset71 campaign, then selection | `$OUT_ROOT/asyn` | 10 cores, 3 h |
| `check.sbatch` | after all three succeed: `pytest jaxent/tests/e2e -m e2e_full` recomputes every selection and regenerates every chapter figure, comparing them with the golden tables and the golden figure data (`figure_data.yaml`) | | 2 cores, 4 h |

Each job runs the example's `e2e.sh` with `JOBS` = the cores SLURM gave it, so its commands and flags are the ones
in that example's REPRODUCE.md. Every stage that has a golden counterpart compares against it and fails the job on a
difference: TeaA and aSyn picks (`picks.csv`), MoPrP narrative tables and selected strengths. Differences that do not
reach the chapter figures (TeaA oracle picks and per-strength sweep, MoPrP `_kofL2_` arms) are listed without failing. Logs go to
`$OUT_ROOT/logs`. The figure checks need the aSyn `figures` bundle tier as well; they allow the figure tolerances of
each example's `figure_data.yaml` (for example recovery 0.5 points, free energy 0.1 kT), so a different CPU can pass.

Times are from the original runs on a 10-core workstation (REPRODUCE.md, `4_aSyn/fitting/campaign_records`); adjust
`--time` for your nodes. Memory was not measured, so no `--mem` is requested: pass one to `submit.sh` if your cluster's
default is small.

To check finished campaigns again without resubmitting:

```bash
E2E_FULL_OUT=$OUT_ROOT pytest jaxent/tests/e2e -m e2e_full -v     # E2E_FULL_STRICT=1: fail, not skip, when an output is missing
```
