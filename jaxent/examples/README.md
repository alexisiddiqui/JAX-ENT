# JAX-ENT examples

Each supported example reproduces one experiment of the thesis chapter from versioned data bundles.

| Example | Experiment | Guide | Regression script |
|---|---|---|---|
| `1_IsoValidation_OMass` | TeaA synthetic population recovery | [REPRODUCE.md](1_IsoValidation_OMass/REPRODUCE.md) | `e2e.sh` |
| `2_CrossValidation` | MoPrP uptake and opening restraints | [REPRODUCE.md](2_CrossValidation/REPRODUCE.md) | `e2e.sh` |
| `4_aSyn` | α-synuclein conditions and sampling | [REPRODUCE.md](4_aSyn/REPRODUCE.md) | `e2e.sh` |
| `predict_traj` | directory-level and clustered trajectory prediction | [README.md](predict_traj/README.md) | – |
| `common` | shared loading, optimisation, losses, plotting, `bundles.py`, `compare_runs.py`, `compare_picks.py`, `compare_outputs.py` | – | – |

## Quick check

```bash
# pinned environment (Python 3.13.1, versions from uv.lock)
uv venv -p 3.13.1 .venv && source .venv/bin/activate
uv export --frozen --no-hashes --no-emit-project > requirements.lock.txt
uv pip install -r requirements.lock.txt && uv pip install --no-deps .

# data for one example, then a one-fit regression check against the golden bundle
uv pip install gdown     # bundles download from Google Drive: https://drive.google.com/drive/folders/1_VKVyjodQPiDM-1aA2BsYHvgv4j0hwMe
python -m jaxent.examples.common.bundles unpack 4_aSyn inputs --dest .
python -m jaxent.examples.common.bundles unpack 4_aSyn golden --dest .
PY=python OUT=/tmp/jaxent_e2e bash jaxent/examples/4_aSyn/e2e.sh smoke
```

With the pinned versions, the smoke stage of every example matches the saved campaign result: bitwise on the processor
type that made it (AVX-512), and within the small limits listed in `common/compare_runs.py` on another one.

## Regression tests

With all bundles unpacked, `pytest jaxent/tests/e2e -m e2e_smoke` runs the smoke stage of every example (TeaA residue and pepsin,
MoPrP, aSyn; about 6 min on 10 cores) against the golden runs. `pytest jaxent/tests/e2e -m e2e_splits` rebuilds every data split the chapters use with
its own script from the `inputs` bundle (under a minute) and requires the same folds, file for file, as the bundled
splits (`common/compare_outputs.py`; split plots are not compared). With the `raw` bundles (trajectories, 2.6 GB in all),
`pytest jaxent/tests/e2e -m e2e_features` rebuilds every feature set the fits read (about 45 min, 40 of them aSyn) and
requires the arrays of the `inputs` bundle exactly. `pytest jaxent/tests/e2e -m e2e_figures` regenerates every
chapter figure from the golden selections (about 5 min) and compares the numbers each figure plots with the golden
figure data (`<example>/figure_data.yaml`, `common/compare_figure_data.py`). The full campaigns run on SLURM with
[slurm/submit.sh](slurm/README.md), which ends with `pytest jaxent/tests/e2e -m e2e_full`: every selection is recomputed from the new
fits and compared with the golden tables (`common/compare_picks.py`: the strengths behind the chapter figures must agree,
other differences are listed), and every figure is regenerated and checked within its tolerances. `e2e.sh` refuses to run with modified tracked files
(`E2E_ALLOW_DIRTY=1` overrides), and the run manifests record the command line, package versions and git state
(`common/provenance.py`).

## Not in this release

The older experiments (ATLAS_BV, 3_CrossValidationBV, 5_SAXS, combined_fixed_effects, the MoPrP/TeaA policy-sidecar
runs, the OMC hierarchical analyses and the deprecated notebooks) are preserved on the `archive` branch
(tag `archive-2026-12-21`), where they run as they did.

The older research scripts in these examples (the pre-chapter `*_ISO_TRI_BI` pipeline, `run_maxent_parallel*.sh`
launchers, covariance and sigma investigations, and policy sidecars) are on the same `archive` branch. The OMC
control and hybrid analyses (`1_IsoValidation_OMass/analysis/omc_*`, launched via `commands.sh`) remain.
