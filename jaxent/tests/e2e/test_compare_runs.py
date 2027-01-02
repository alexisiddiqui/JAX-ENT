"""Unit tests of the run, weight-file and pick comparators (default test selection; no bundles needed)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from jaxent.examples.common.compare_picks import compare_picks, matches
from jaxent.examples.common.compare_runs import compare_histories, compare_weight_files, weight_gap


def params(w, bc=0.35, term_weight=0.15):
    return SimpleNamespace(frame_weight_simplex=np.asarray(w, float),
                           leaves={"bv_bc": np.array([bc]), "forward_model_weights": np.array([term_weight])})


def history(w, total=(2.0, 1.0), terms=(0.5, 1e-8), bc=0.35, steps=None, term_weight=0.15):
    losses = [SimpleNamespace(total_train_loss=np.array([t]), train_losses=np.array(terms), val_losses=np.array(terms))
              for t in total]
    steps = steps or range(len(total))
    return SimpleNamespace(states=[SimpleNamespace(step=s, params=params(w, bc, term_weight), losses=x)
                                   for s, x in zip(steps, losses)])


def problems(new, ref):
    return compare_histories(new, ref, leaves_of=lambda p: p.leaves.items())[1]


W = np.full(4, 0.25)


def moved(share):
    """W with `share` of the total weight moved from one frame to another."""
    return W + np.array([share, -share, 0, 0])


def test_weight_gap_is_the_share_of_weight_that_moves():
    assert np.isclose(weight_gap(moved(1e-3), W), 1e-3)
    assert weight_gap(3 * W, W) == 0                         # unnormalised input


def test_identical_histories_are_bitwise():
    assert compare_histories(history(W), history(W), leaves_of=lambda p: p.leaves.items()) == (True, [])


def test_rounding_sized_differences_pass_but_are_not_bitwise():
    new = history(moved(1.1e-6), total=(2.0, 1.0003), terms=(0.5 * (1 + 1.2e-5), 3e-8))
    assert compare_histories(new, history(W), leaves_of=lambda p: p.leaves.items()) == (False, [])


def test_jax_version_sized_differences_pass():
    """Measured between JAX versions: the last digit of the fixed loss-term weights, and a term that is zero."""
    assert problems(history(W, term_weight=0.15 * (1 + 1e-7)), history(W)) == []
    assert problems(history(W, terms=(0.5, -4.25e-7)), history(W, terms=(0.5, -2.1e-8))) == []


def test_each_limit_fails_on_its_own():
    assert any("weights" in p for p in problems(history(moved(9e-6)), history(W)))         # the old constant step
    assert any("total" in p for p in problems(history(W, total=(2.0, 1.002)), history(W)))
    assert any("train_losses" in p for p in problems(history(W, terms=(0.5001, 1e-8)), history(W)))
    assert any("train_losses" in p for p in problems(history(W, terms=(0.5, 4e-6)), history(W)))
    assert any("bv_bc" in p for p in problems(history(W, bc=0.35 + 1e-12), history(W)))
    assert any("forward_model_weights" in p for p in problems(history(W, term_weight=0.15 * (1 + 1e-5)), history(W)))
    assert problems(history(W, total=(1.0,)), history(W)) != []
    assert any("steps" in p for p in problems(history(W, steps=[0, 2]), history(W)))
    assert problems(history(np.array([np.nan, 0.5, 0.25, 0.25])), history(W)) != []


def test_weight_files(tmp_path):
    def save(name, w, lam=1.0):
        np.savez(tmp_path / name, logp0=np.log(w), p0=w, fold_weights=np.array([w, W]), lam=np.array(lam))
        return tmp_path / name

    ref = save("ref.npz", W)
    assert compare_weight_files(save("same.npz", W), ref) == (True, [])
    assert compare_weight_files(save("near.npz", moved(1e-6)), ref) == (False, [])
    assert compare_weight_files(save("far.npz", moved(9e-6)), ref)[1] != []
    assert compare_weight_files(save("lam.npz", W, lam=1.0 + 1e-12), ref)[1] != []         # not weights: identical
    np.save(tmp_path / "a.npy", moved(1e-6))
    np.save(tmp_path / "b.npy", W)
    assert compare_weight_files(tmp_path / "a.npy", tmp_path / "b.npy") == (False, [])


def picks(**changes):
    d = pd.DataFrame(dict(rule=["D", "D", "oracle"], split=[0, 1, 0], S=[0.1, 0.0, 10.0], kind=["final"] * 3,
                          F=[1.0, 2.0, 3.0]))
    for col, (row, value) in changes.items():
        d.loc[row, col] = value
    return d


def run_picks(new):
    gold = picks()
    return compare_picks(new, gold, ["rule", "split"], required=~matches(gold, ["rule=oracle"]), same=["kind"])


def test_picks_required_rows_and_notes():
    assert run_picks(picks()) == ([], [])
    assert run_picks(picks(S=(0, 0.1 * (1 + 1e-15)))) == ([], [])                          # last-digit rounding
    assert run_picks(picks(S=(0, 0.1334)))[0] != []
    assert run_picks(picks(S=(1, 0.1)))[0] != []                                           # prior (S = 0) to a fit
    assert run_picks(picks(kind=(0, "prior")))[0] != []
    listed = run_picks(picks(S=(2, 13.0)))
    assert listed[0] == [] and listed[1] != []                                             # oracle: listed only
    drift = run_picks(picks(F=(0, 1.00001)))
    assert drift[0] == [] and drift[1] != []
    assert run_picks(picks().iloc[:2])[0] != []
    assert run_picks(picks().sample(frac=1, random_state=0)) == ([], [])                   # row order is irrelevant
