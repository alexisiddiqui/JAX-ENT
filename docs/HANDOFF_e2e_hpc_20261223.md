# Handoff: full end-to-end regression on HPC (SLURM)

Goal: rerun the complete thesis-chapter campaigns of the three examples (TeaA, MoPrP, α-synuclein) on the cluster.
Then check that every recomputed selection and every regenerated chapter figure matches the golden results.

The run passed in full on Celestial (2026-12-22/23, details below). The HPC run confirms the result on a second
machine and exercises the SLURM path (`jaxent/examples/slurm/`), which so far has only been dry-run.

## Code

- Run from a **git checkout**, not an archive. The e2e scripts record the git state in every manifest and refuse to
  run with modified tracked files (`E2E_ALLOW_DIRTY=1` overrides; don't use it for the reference run).
- Branch: `e2e-harness` (commits e42a1e3 and e06e997) until its PR is merged, then `main`. Celestial ran e06e997.

## 1. Environment (pinned, CPU)

```bash
git clone https://github.com/alexisiddiqui/JAX-ENT.git && cd JAX-ENT && git checkout e2e-harness
uv venv -p 3.13.1 .venv && source .venv/bin/activate
uv export --frozen --no-hashes --no-emit-project > /tmp/requirements.lock.txt   # outside the repo: keeps the tree clean
uv pip install -r /tmp/requirements.lock.txt pytest gdown
uv pip install --no-deps .
python -c "import jax, jaxent; print(jax.__version__, jaxent.__version__)"       # expect 0.4.35 0.6.0
```

The pins are jax 0.4.35, jaxlib 0.4.34, optax 0.2.4, numpy 2.2.1 and MDAnalysis 2.8.0. Use CPU nodes: the golden
results are CPU results.

## 2. Data bundles (8 tarballs, Google Drive)

The bundles are on Drive in folder `1_VKVyjodQPiDM-1aA2BsYHvgv4j0hwMe`. `bundles.py` downloads each tarball with
gdown, checks its sha256 against `bundle.yaml` and unpacks it into the checkout. The unpacked files are gitignored,
so the tree stays clean.

```bash
B="python -m jaxent.examples.common.bundles"
for t in inputs golden;       do $B unpack 1_IsoValidation_OMass $t --dest .; done
for t in inputs golden study; do $B unpack 2_CrossValidation    $t --dest .; done
for t in inputs golden figures; do $B unpack 4_aSyn             $t --dest .; done
git status --porcelain --untracked-files=no    # must print nothing
```

Run this on a login node: `unpack` downloads the tarball itself. `--download-dir` chooses where the tarball is
saved. To reuse a tarball you already have, pass `--tarball <file>`. On Celestial they are in
`/home/alexi/Documents/JAX-ENT/_release_snapshot_20261221/bundles/`.

## 3. Pre-flight (on a compute node, about 10 min)

```bash
pytest jaxent/tests/e2e -m e2e_smoke   -v    # 4 tests: one fit per example, bitwise against golden (about 6 min on 10 cores)
pytest jaxent/tests/e2e -m e2e_figures -v    # 4 tests: regenerate every chapter figure from golden selections, compare figure data
pytest jaxent/tests/e2e/test_compare_figure_data.py   # 7 comparator unit tests
```

All 15 must pass before you submit. A bitwise failure in smoke on the HPC CPU is information, not necessarily a
regression: the full check uses tolerances. Note any such failure and continue.

## 4. Submit

```bash
PY=$PWD/.venv/bin/python OUT_ROOT=/abs/scratch/jaxent_e2e \
  bash jaxent/examples/slurm/submit.sh --account=<account> --partition=<cpu partition>
```

`OUT_ROOT` must be absolute, outside the repository, and have about **60 GB** free. `submit.sh` submits four jobs:

| Job | Requested | Celestial reference (2 parallel streams of 10 jobs on 20 cores, so slower than alone) |
|---|---|---|
| `teaa.sbatch` (array 0-1: residue, pepsin) | 10 cores, 12 h | about 10 h per layout; about 6 h alone (REPRODUCE.md) |
| `moprp.sbatch` (10,692 fits) | 10 cores, 24 h | 31 h; about 13 h 40 min alone (REPRODUCE.md) |
| `asyn.sbatch` (array 0-6, one per ensemble) | 10 cores, 3 h | 4 h for all 7 in sequence, so about 35 min each |
| `check.sbatch` (after all succeed) | 2 cores, 4 h | 15.5 min |

Points to settle before submitting:
- **MoPrP wall time.** 24 h is about 1.75× the standalone estimate. On slower cores, or if the cluster caps at 24 h,
  raise it. Edit `#SBATCH --time` in `moprp.sbatch` with `E2E_ALLOW_DIRTY=1`, or submit `moprp.sbatch` by hand with
  `--time`. Arguments given to `submit.sh` go to every job, so `--time` there changes all four. MoPrP can resume: resubmit
  `moprp.sbatch`, and fits whose history and config exist with the same spec are skipped (`completed()` in
  `run_moprp_recipe_sidecars.py`).
- **Memory** was never measured, so no `--mem` is requested. If the cluster's default per CPU is small, pass e.g.
  `--mem-per-cpu=4G` to `submit.sh`.
- Threads: each fit runs with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=2`, and `JOBS` follows
  `SLURM_CPUS_PER_TASK`.

## 5. Watch and collect

- Logs: `$OUT_ROOT/logs/` (`e2e-<name>-<jobid>[_<task>].out`). Every fit prints `Fit <name>: exit N`, so
  `grep -c ': exit 0'` and `grep ': exit [1-9]'` give progress and failures.
- Lines to look for:
  - TeaA: `PICKS IDENTICAL` once per round, then `FIGURE DATA MATCHES`.
  - aSyn: `PICKS IDENTICAL` once per ensemble.
  - MoPrP: `FIGURE DATA MATCHES` after the narrative bars.
- Verdict: the `e2e-check-<jobid>.out` file. Celestial result: **9 passed, 15 deselected**:
  - `test_full_teaa[round1|round2 × residue|pepsin]`
  - `test_full_teaa_figures[residue|pepsin]`
  - `test_full_moprp`
  - `test_full_asyn`
  - `test_full_asyn_figures`
- To check the outputs again without refitting: `E2E_FULL_STRICT=1 E2E_FULL_OUT=$OUT_ROOT pytest jaxent/tests/e2e -m e2e_full -v`.

## 6. Reference: the Celestial run (code e06e997, 2026-12-22 03:26 → 2026-12-23 10:54 UTC)

| Example | Fits | Selections | Figure data |
|---|---|---|---|
| TeaA residue / pepsin | 2,952 each, all exit 0 | rounds 1 and 2 picks identical, 180 rows | 10/10 tables within tolerance |
| MoPrP | 10,692, all exit 0 | S and s_index identical in the 4 stage selections | 2/2 narrative tables within tolerance |
| aSyn | 7 ensembles | 7/7 picks identical (48 rows) | 117 tables within tolerance |

A visual check against `jaxent_chapter.pdf` confirmed the following:
- Figures 4.2, 4.3, 4.5, 4.8, 4.9, B.1, B.2 and B.3 show the same data as the chapter.
- The harness does not regenerate Figures 4.4 A–D, 4.4 H, 4.6 or 4.7, so these are not covered. The user decided
  not to add them for now.

Archive of the run (logs, manifests, all outputs, no venv): `/home/alexi/e2e_runs/e2e_run_20261222.tar.zst`. Its
`run_all.sh` is the non-SLURM driver used on Celestial.

## 7. If something differs

- **A tolerance failure in figure data:** the comparator names the table, column, row and difference. Compare it with
  the tolerance in that example's `figure_data.yaml`.
  - A small excess on a new CPU is a platform difference. Report it; don't widen the tolerance without the user.
  - A large one is a regression: diff the run's manifest provenance (versions, git) against Celestial's.
- **`PICKS` not identical:** selection is discrete, so a near-tie can flip on another CPU. Report which ensemble, rule
  and split changed, and by how much the selection scores differed.
- Don't change code, tolerances or golden data on the cluster. Any decision about thesis-relevant numbers is the
  user's.

## Known loose ends (not blockers)

- The `run_iso_recipe` and select scripts have wrong defaults, and the aSyn data scripts have hard-coded paths. The
  e2e scripts pass explicit flags, so neither affects the run.
- `jaxent/tests/manual/mdtraj` fails to collect without mdtraj. That is unrelated; the e2e markers don't touch it.
