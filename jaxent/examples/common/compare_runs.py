"""Compare a new fit, or a new set of prior weights, with the golden one, for the example e2e smoke tests.

    python -m jaxent.examples.common.compare_runs <new_results.hdf5> <reference_results.hdf5> [--exact]
    python -m jaxent.examples.common.compare_runs <new.npy|npz> <reference.npy|npz> [--exact]

The same code on the same processor type gives BITWISE IDENTICAL results. Another processor type or JAX version rounds
differently, so a fit also passes (WITHIN LIMITS) when it agrees with the reference within the limits below; --exact
turns them off. The limits sit between the largest rounding differences measured on the four smoke fits (AVX-512
against AVX2, 2026-12-26; JAX 0.4.35 against nine versions up to 0.12.2, 2026-12-27) and the gap to the same fits with
a constant optimiser step, which must still fail.

    quantity                                          limit             AVX-512 vs AVX2   JAX versions   constant step
    frame weights, share of the total that moves      5e-6 (0.0005 %)   1.1e-6            1.4e-6         9e-6 to 1e-3
    total training loss, every saved state            1e-3 relative     3.2e-4            3.7e-4         up to 3.3e-3
    final train / validation loss terms               1e-4 relative,    1.2e-5            2.0e-5         up to 9e-3
                                                      or 1e-6 absolute  2.3e-8            4.0e-7         up to 4e-6
    fixed weights of the loss terms                   1e-6 relative     identical         1.0e-7         identical
    model parameters, saved steps, other arrays       identical         identical         identical

Exits 0 when the comparison passes, 1 otherwise.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

WEIGHT_GAP = 5e-6      # share of the total frame weight (0.0005 %)
TOTAL_LOSS_REL = 1e-3
LOSS_TERM_REL = 1e-4
LOSS_TERM_ABS = 1e-6   # for terms that are zero up to rounding, e.g. a satisfied restraint
FIXED_WEIGHT_REL = 1e-6   # the fixed weights of the loss terms, rescaled to sum to 1, which rounds the last digit
WEIGHT_ARRAYS = ("p0", "logp0", "fold_weights")   # in the prior npz files; every other array must be identical


def leaves(obj, prefix=""):
    """(dotted name, float array) for every array-like leaf of nested dataclasses / lists."""
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            yield from leaves(getattr(obj, f.name), f"{prefix}{f.name}.")
    elif isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            yield from leaves(x, f"{prefix}{i}.")
    else:
        try:
            yield prefix.rstrip("."), np.asarray(obj, float)
        except (TypeError, ValueError):
            pass


def weight_gap(new, ref):
    """Share of the total weight that has to move to turn `ref` into `new` (largest over rows for 2-D arrays)."""
    new, ref = (np.atleast_2d(np.asarray(x, float)) for x in (new, ref))
    new, ref = (x / x.sum(axis=1, keepdims=True) for x in (new, ref))
    return float((0.5 * np.abs(new - ref).sum(axis=1)).max())


def _weights_problem(name, new, ref):
    if new.shape != ref.shape:
        return [f"{name}: shape {new.shape} vs {ref.shape}"]
    gap = weight_gap(new, ref)
    return [] if gap <= WEIGHT_GAP else [f"{name}: {gap:.2e} of the total weight moves (limit {WEIGHT_GAP:g})"]


def _loss_problem(name, new, ref, rel, absolute=0.0):
    if new.shape != ref.shape:
        return [f"{name}: shape {new.shape} vs {ref.shape}"]
    d = np.abs(new - ref)
    ok = d <= np.maximum(rel * np.abs(ref), absolute)
    return [] if ok.all() else [f"{name}: {int((~ok).sum())} of {ok.size} outside the limit, max |d| {d.max():.2e}"]


def compare_histories(a, b, leaves_of=leaves):
    """(bitwise, problems) for new history `a` against reference `b`; no problems means within the limits."""
    if len(a.states) != len(b.states):
        return False, [f"number of states: {len(a.states)} vs {len(b.states)}"]
    x, y = a.states[-1], b.states[-1]
    bitwise, problems = True, []
    if [int(s.step) for s in a.states] != [int(s.step) for s in b.states]:
        bitwise = False
        problems.append("saved steps differ")

    pa, pb = dict(leaves_of(x.params)), dict(leaves_of(y.params))
    if sorted(pa) != sorted(pb):
        return False, problems + [f"parameters differ: {sorted(pa)} vs {sorted(pb)}"]
    for k in pb:
        if not np.array_equal(pa[k], pb[k]):
            bitwise = False
            if k == "forward_model_weights":
                problems += _loss_problem(k, pa[k], pb[k], FIXED_WEIGHT_REL)
            elif not k.endswith("frame_weight_logits"):   # the logits are compared as weights, below
                problems.append(f"{k}: not identical")
    wa, wb = (np.asarray(s.params.frame_weight_simplex, float) for s in (x, y))
    bitwise &= np.array_equal(wa, wb)
    problems += _weights_problem("frame weights", wa, wb)

    ta, tb = (np.array([np.asarray(s.losses.total_train_loss, float).sum() for s in h.states]) for h in (a, b))
    bitwise &= np.array_equal(ta, tb)
    problems += _loss_problem("total_train_loss trajectory", ta, tb, TOTAL_LOSS_REL)
    for f in ("train_losses", "val_losses"):
        la, lb = (np.asarray(getattr(s.losses, f), float) for s in (x, y))
        bitwise &= np.array_equal(la, lb)
        problems += _loss_problem(f"final {f}", la, lb, LOSS_TERM_REL, LOSS_TERM_ABS)
    return bool(bitwise), problems


def compare_weight_files(new_path, ref_path):
    """(bitwise, problems) for two prior-weight files: .npy (weights) or .npz (WEIGHT_ARRAYS are weights)."""
    a, b = np.load(new_path), np.load(ref_path)
    if isinstance(b, np.ndarray):
        a, b = {"p0": a}, {"p0": b}
    if sorted(a) != sorted(b):
        return False, [f"arrays differ: {sorted(a)} vs {sorted(b)}"]
    bitwise, problems = True, []
    for k in b:
        if np.array_equal(a[k], b[k]):
            continue
        bitwise = False
        if k not in WEIGHT_ARRAYS:
            problems.append(f"{k}: not identical")
        else:
            to_weights = np.exp if k == "logp0" else np.asarray
            problems += _weights_problem(k, to_weights(a[k]), to_weights(b[k]))
    return bitwise, problems


def compare(new_path, ref_path, exact=False) -> bool:
    if Path(ref_path).suffix in (".npy", ".npz"):
        bitwise, problems = compare_weight_files(new_path, ref_path)
    else:
        from jaxent.src.utils.hdf import load_optimization_history_from_file as load
        bitwise, problems = compare_histories(load(str(new_path)), load(str(ref_path)))
    for p in problems:
        print(f"  DIFF {p}")
    ok = bitwise or not (exact or problems)
    print("BITWISE IDENTICAL" if bitwise else "WITHIN LIMITS" if ok else "DIFFERS", Path(new_path).name)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("new", help="results.hdf5, or prior weights (.npy, .npz), of the new run")
    ap.add_argument("reference", help="the reference (golden) file")
    ap.add_argument("--exact", action="store_true", help="require bitwise identity")
    args = ap.parse_args(argv)
    return 0 if compare(args.new, args.reference, args.exact) else 1


if __name__ == "__main__":
    sys.exit(main())
