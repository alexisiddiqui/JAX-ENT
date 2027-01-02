"""End-to-end regression tests of the three thesis-chapter examples (TeaA, MoPrP, alpha-synuclein).

Both kinds drive the examples' own `e2e.sh` scripts, which hold the exact flags and the golden comparisons:

    pytest jaxent/tests/e2e -m e2e_smoke     # minutes: one fit per example against the golden bundle (limits: compare_runs.py)
    pytest jaxent/tests/e2e -m e2e_splits    # minutes: every thesis data split rebuilt by its own script from the inputs
                            # bundle; the fold sets must equal the bundled splits exactly (compare_outputs.py)
    pytest jaxent/tests/e2e -m e2e_features  # ~45 min (aSyn ~40): every feature set the fits read rebuilt from the
                            # trajectories of the raw bundle; must equal the features in the inputs bundle exactly
    pytest jaxent/tests/e2e -m e2e_figures   # minutes: every chapter figure regenerated from the golden selections; the numbers each
                            # figure plots must equal the golden figure data (figure_data.yaml per example)
    E2E_FULL_OUT=/abs/dir pytest jaxent/tests/e2e -m e2e_full
                            # after the full campaigns ran into that directory (jaxent/examples/slurm/): recompute
                            # the selections, regenerate the figures and compare both with golden (figures within
                            # the figure tolerances of figure_data.yaml); E2E_FULL_STRICT=1 turns missing outputs or
                            # bundles into failures instead of skips

Needs the examples' `inputs` and `golden` bundles unpacked into the repository (jaxent/examples/README.md, "Data");
a test is skipped when its bundles are missing. Commands run with this interpreter (`PY=sys.executable`), so jaxent
must be installed in it. `e2e.sh` refuses to run with modified tracked files unless E2E_ALLOW_DIRTY=1 is set.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "jaxent" / "examples"
TEAA, MOPRP, ASYN = "1_IsoValidation_OMass", "2_CrossValidation", "4_aSyn"

# id -> (example, extra environment). The ids are also the per-example subdirectories of E2E_FULL_OUT that the
# SLURM scripts write.
CASES = {
    "teaa_residue": (TEAA, {"LAYOUT": "residue"}),
    "teaa_pepsin": (TEAA, {"LAYOUT": "pepsin"}),
    "moprp": (MOPRP, {}),
    "asyn": (ASYN, {}),
}


def bundles_present(example, tiers=("inputs", "golden")):
    for tier in tiers:
        r = subprocess.run([sys.executable, "-I", "-m", "jaxent.examples.common.bundles", "verify", example, tier,
                            "--root", str(REPO)], capture_output=True, text=True)
        if r.returncode != 0:
            return False
    return True


def run_e2e(example, stage, out, env):
    cmd = ["bash", str(EXAMPLES / example / "e2e.sh"), stage]
    full_env = {**os.environ, "PY": sys.executable, "OUT": str(out), **env}
    r = subprocess.run(cmd, env=full_env, capture_output=True, text=True)
    log = Path(out) / f"pytest_{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    tail = "\n".join((r.stdout + r.stderr).splitlines()[-40:])
    assert r.returncode == 0, f"e2e.sh {stage} exited {r.returncode} (full log: {log})\n{tail}"
    return r.stdout


@pytest.mark.e2e_smoke
@pytest.mark.parametrize("case", list(CASES))
def test_smoke(case, tmp_path):
    example, env = CASES[case]
    if not bundles_present(example):
        pytest.skip(f"{example}: inputs/golden bundles not unpacked")
    stdout = run_e2e(example, "smoke", tmp_path / case, env)
    assert "PASS" in stdout


SPLIT_TIERS = {TEAA: ("inputs",), MOPRP: ("inputs", "golden"), ASYN: ("inputs", "golden")}


@pytest.mark.e2e_splits
@pytest.mark.parametrize("case", list(CASES))
def test_splits(case, tmp_path):
    example, env = CASES[case]
    if not bundles_present(example, SPLIT_TIERS[example]):
        pytest.skip(f"{example}: bundles {SPLIT_TIERS[example]} not unpacked")
    stdout = run_e2e(example, "splits", tmp_path / case, env)
    assert "SPLITS MATCH" in stdout and "SPLITS DIFFER" not in stdout


FEATURE_TIERS = ("inputs", "raw")


@pytest.mark.e2e_features
@pytest.mark.parametrize("case", ["teaa_residue", "moprp", "asyn"])   # TeaA's features do not depend on the layout
def test_features(case, tmp_path):
    example, env = CASES[case]
    if not bundles_present(example, FEATURE_TIERS):
        pytest.skip(f"{example}: bundles {FEATURE_TIERS} not unpacked")
    stdout = run_e2e(example, "features", tmp_path / case, env)
    assert "FEATURES MATCH" in stdout and "FEATURES DIFFER" not in stdout


def missing(reason):
    """Skip, or fail under E2E_FULL_STRICT=1 (set by the SLURM check job, where every output must exist)."""
    if os.environ.get("E2E_FULL_STRICT") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


FIGURE_TIERS = {TEAA: ("inputs", "golden"), MOPRP: ("inputs", "golden"), ASYN: ("inputs", "golden", "figures")}


@pytest.mark.e2e_figures
@pytest.mark.parametrize("case", list(CASES))
def test_figures(case, tmp_path):
    example, env = CASES[case]
    if not bundles_present(example, FIGURE_TIERS[example]):
        pytest.skip(f"{example}: bundles {FIGURE_TIERS[example]} not unpacked")
    stdout = run_e2e(example, "figures", tmp_path / case, {**env, "FROM": "golden", "GOLDEN": "1"})
    assert "FIGURE DATA MATCHES" in stdout


def full_out(case):
    root = os.environ.get("E2E_FULL_OUT")
    if not root:
        pytest.skip("E2E_FULL_OUT is not set (the output root of the full campaigns)")
    out = Path(root) / case
    if not out.is_dir():
        missing(f"no full-campaign output at {out}")
    return out


@pytest.mark.e2e_full
@pytest.mark.parametrize("case", ["teaa_residue", "teaa_pepsin"])
@pytest.mark.parametrize("round_", ["round1", "round2"])
def test_full_teaa(case, round_):
    out = full_out(case)
    example, env = CASES[case]
    campaign = out / f"{round_}_{env['LAYOUT']}"
    if not (campaign / "manifest.json").exists():
        missing(f"campaign not run: {campaign}")
    if not bundles_present(example):
        missing(f"{example}: inputs/golden bundles not unpacked")
    stdout = run_e2e(example, "select", out, {**env, "CAMPAIGN": str(campaign)})
    assert "PICKS MATCH" in stdout


@pytest.mark.e2e_full
@pytest.mark.parametrize("case", ["teaa_residue", "teaa_pepsin"])
def test_full_teaa_figures(case):
    out = full_out(case)
    example, env = CASES[case]
    for r in ("round1", "round2"):
        if not (out / f"{r}_{env['LAYOUT']}" / "_selection" / "picks.csv").exists():
            missing(f"{r} not selected in {out}")
    if not bundles_present(example):
        missing(f"{example}: inputs/golden bundles not unpacked")
    stdout = run_e2e(example, "figures", out, {**env, "FROM": "run"})
    assert "FIGURE DATA MATCHES" in stdout


@pytest.mark.e2e_full
def test_full_moprp():
    out = full_out("moprp")
    if not (out / "campaign" / "manifest.json").exists():
        missing(f"campaign not run: {out / 'campaign'}")
    if not bundles_present(MOPRP):
        missing(f"{MOPRP}: inputs/golden bundles not unpacked")
    # the narrative bars from this run's own selections; their plotted numbers within the figure tolerances
    stdout = run_e2e(MOPRP, "plot", out, {"GOLDEN": "0"})
    assert "PLOT PASSED" in stdout
    # and the strengths the chapter figure uses: rule D, final states, arms with fixed rate offsets. The offset-fitting
    # arms (kofL2) keep a constant step on the offsets, so their picks still depend on the processor: listed only.
    from jaxent.examples.common.compare_picks import main as compare_picks

    for d in ("_moprp_pool_xa2C_20261122", "_moprp_p1_20261124", "_moprp_nosoft_20261126", "_moprp_p2_rw_20261128"):
        new, gold = (str(p / d / "selection.csv") for p in (out / "analysis", EXAMPLES / MOPRP / "analysis"))
        assert compare_picks([new, gold, "--keys", "ensemble", "arm", "split_idx", "rule", "pool", "--where", "rule=D",
                              "pool=final", "--except", "arm=*kofL2*"]) == 0, f"{d}: selected strengths differ"


@pytest.mark.e2e_full
def test_full_asyn():
    out = full_out("asyn")
    if not list(out.glob("_resPF_offset71_seqclu3_*_SigmaMSE_2000")):
        missing(f"campaigns not run: no _resPF_offset71_seqclu3_* in {out}")
    if not bundles_present(ASYN):
        missing(f"{ASYN}: inputs/golden bundles not unpacked")
    stdout = run_e2e(ASYN, "select", out, {})
    assert "PICKS DIFFER" not in stdout and "PICKS MATCH" in stdout


@pytest.mark.e2e_full
def test_full_asyn_figures():
    out = full_out("asyn")
    if not list(out.glob("_resPF_offset71_seqclu3_*_SigmaMSE_2000/_selection/picks.csv")):
        missing(f"campaigns not selected: no picks in {out}")
    if not bundles_present(ASYN, FIGURE_TIERS[ASYN]):
        missing(f"{ASYN}: bundles {FIGURE_TIERS[ASYN]} not unpacked")
    stdout = run_e2e(ASYN, "figures", out, {"FROM": "run"})
    assert "FIGURE DATA MATCHES" in stdout
