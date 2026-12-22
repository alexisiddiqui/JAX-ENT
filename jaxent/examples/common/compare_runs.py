"""Bitwise comparison of two jaxent optimisation histories (HDF5), used by the example e2e smoke tests.

    python -m jaxent.examples.common.compare_runs <new_results.hdf5> <reference_results.hdf5>

Compares every array leaf of the final parameters, the final train/val losses and the total-train-loss trajectory
over all saved states. Prints BITWISE IDENTICAL and exits 0, or lists the differing leaves and exits 1.
"""
import argparse
import dataclasses
import sys

import numpy as np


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


def compare(new_path, ref_path) -> bool:
    from jaxent.src.utils.hdf import load_optimization_history_from_file as load

    a, b = load(str(new_path)), load(str(ref_path))
    ok = len(a.states) == len(b.states)
    if not ok:
        print(f"  DIFF number of states: {len(a.states)} vs {len(b.states)}")
    for (ka, x), (kb, y) in zip(leaves(a.states[-1].params), leaves(b.states[-1].params)):
        same = ka == kb and x.shape == y.shape and np.array_equal(x, y)
        ok &= same
        if not same:
            print(f"  DIFF {ka}: max|d| {np.abs(x - y).max() if x.shape == y.shape else 'shape'}")

    def traj(h):
        return np.array([np.asarray(s.losses.total_train_loss, float).sum() for s in h.states])

    if not np.array_equal(traj(a), traj(b)):
        ok = False
        print("  DIFF total_train_loss trajectory")
    for f in ("train_losses", "val_losses"):
        if not np.array_equal(np.asarray(getattr(a.states[-1].losses, f)), np.asarray(getattr(b.states[-1].losses, f))):
            ok = False
            print(f"  DIFF final {f}")
    print("BITWISE IDENTICAL" if ok else "DIFFERS", f"({len(a.states)} states)")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("new", help="results.hdf5 of the new run")
    ap.add_argument("reference", help="results.hdf5 of the reference (golden) run")
    args = ap.parse_args(argv)
    return 0 if compare(args.new, args.reference) else 1


if __name__ == "__main__":
    sys.exit(main())
