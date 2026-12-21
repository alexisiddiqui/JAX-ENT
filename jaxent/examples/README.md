# JAX-ENT examples

Each supported example reproduces one experiment of the thesis chapter from versioned data bundles.

| Example | Experiment | Guide | Regression script |
|---|---|---|---|
| `1_IsoValidation_OMass` | TeaA synthetic population recovery | [REPRODUCE.md](1_IsoValidation_OMass/REPRODUCE.md) | `e2e.sh` |
| `2_CrossValidation` | MoPrP uptake and opening restraints | [REPRODUCE.md](2_CrossValidation/REPRODUCE.md) | `e2e.sh` |
| `4_aSyn` | α-synuclein conditions and sampling | [REPRODUCE.md](4_aSyn/REPRODUCE.md) | `e2e.sh` |
| `predict_traj` | directory-level and clustered trajectory prediction | [README.md](predict_traj/README.md) | – |
| `common` | shared loading, optimisation, losses, plotting, `bundles.py`, `compare_runs.py` | – | – |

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

The smoke stage of every example is bitwise identical to the saved campaign result on CPU with the pinned versions.

## Not in this release

The older experiments (ATLAS_BV, 3_CrossValidationBV, 5_SAXS, combined_fixed_effects, the MoPrP/TeaA policy-sidecar
runs, the OMC hierarchical analyses and the deprecated notebooks) are preserved on the `archive` branch
(tag `archive-2026-12-21`), where they run as they did.

Some scripts in the supported examples predate the chapter pipeline (for example the `*_maxent_parallel*.sh`
launchers and `commands.sh`/`alpha-commands.sh`). The chapter results are produced by the commands in each
`REPRODUCE.md`.
