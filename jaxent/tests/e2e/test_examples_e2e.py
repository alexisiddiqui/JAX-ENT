"""End-to-end regression tests of the three thesis-chapter examples (TeaA, MoPrP, alpha-synuclein).

Both kinds drive the examples' own `e2e.sh` scripts, which hold the exact flags and the golden comparisons:

    pytest -m e2e_smoke     # minutes: one fit per example, bitwise against the golden bundle
    E2E_FULL_OUT=/abs/dir pytest -m e2e_full
                            # after the full campaigns ran into that directory (jaxent/examples/slurm/): recompute
                            # the selections and compare them with the golden tables; E2E_FULL_STRICT=1 turns
                            # missing outputs or bundles into failures instead of skips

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


def missing(reason):
    """Skip, or fail under E2E_FULL_STRICT=1 (set by the SLURM check job, where every output must exist)."""
    if os.environ.get("E2E_FULL_STRICT") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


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
    assert "PICKS IDENTICAL" in stdout


@pytest.mark.e2e_full
def test_full_moprp():
    out = full_out("moprp")
    if not (out / "campaign" / "manifest.json").exists():
        missing(f"campaign not run: {out / 'campaign'}")
    if not bundles_present(MOPRP):
        missing(f"{MOPRP}: inputs/golden bundles not unpacked")
    # the narrative bars from this run's own selections, compared with the golden tables
    stdout = run_e2e(MOPRP, "plot", out, {"GOLDEN": "0"})
    assert "PLOT PASSED" in stdout
    # and the selected strengths themselves, exactly (names: D_POOL D_P1 D_NOSOFT D_P2 of e2e.sh)
    import pandas as pd

    key = ["ensemble", "arm", "split_idx", "rule"]
    for d in ("_moprp_pool_xa2C_20261122", "_moprp_p1_20261124", "_moprp_nosoft_20261126", "_moprp_p2_rw_20261128"):
        new, gold = (pd.read_csv(p / d / "selection.csv").sort_values(key).reset_index(drop=True)
                     for p in (out / "analysis", EXAMPLES / MOPRP / "analysis"))
        assert new[key].equals(gold[key]), f"{d}: selected rows differ"
        assert new["s_index"].equals(gold["s_index"]) and new["S"].equals(gold["S"]), f"{d}: selected strengths differ"


@pytest.mark.e2e_full
def test_full_asyn():
    out = full_out("asyn")
    if not list(out.glob("_resPF_offset71_seqclu3_*_SigmaMSE_2000")):
        missing(f"campaigns not run: no _resPF_offset71_seqclu3_* in {out}")
    if not bundles_present(ASYN):
        missing(f"{ASYN}: inputs/golden bundles not unpacked")
    stdout = run_e2e(ASYN, "select", out, {})
    assert "PICKS DIFFER" not in stdout and "PICKS IDENTICAL" in stdout
