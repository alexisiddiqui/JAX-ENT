"""Shaw-MD: concatenate the three DE Shaw multi-model PDB ensembles (a99sb, c36m, c22star) into one XTC.

Frame order is the one used for _cluster_inertia_shaw (project_tris_clusters.py:
mda.Universe(a99sb.pdb, a99sb.pdb, c36m.pdb, c22star.pdb) -> a99sb, c36m, c22star; 2998 + 2998 + 2997 = 8993 frames),
so the coarse labels and shape axes in _cluster_inertia_shaw index the frames of the output directly.  The script
checks this by recomputing the inertia shape axes (resid 1-114 CA) of a few frames against shape_axes.npy.

Writes _aSyn/shaw_MD/{shaw_top.pdb (first a99sb frame), shaw_all_combined.xtc, frame_sources.csv}.
Then featurise as the other MD ensembles (featurise_benchmark.sh settings):
  jaxent-featurise --top_path _aSyn/shaw_MD/shaw_top.pdb --trajectory_path _aSyn/shaw_MD/shaw_all_combined.xtc \
      --output_dir _aSyn/shaw_MD/features --name shaw_featurised bv --switch --peptide_trim 0
"""
from __future__ import annotations

from pathlib import Path

import MDAnalysis as mda
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "_aSyn"
OUT = SRC / "shaw_MD"
PARTS = ("a99sb", "c36m", "c22star")


def shape_axes(ag):
    """I1/I3, I2/I3 of the principal moments (same quantity as inertia_moments_clustering)."""
    ev = np.sort(np.linalg.eigvalsh(ag.moment_of_inertia()))
    return ev[0] / ev[2], ev[1] / ev[2]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    u = mda.Universe(str(SRC / "a99sb.pdb"), *[str(SRC / f"{p}.pdb") for p in PARTS])
    u.trajectory[0]
    u.atoms.write(str(OUT / "shaw_top.pdb"))
    sizes = []
    for p in PARTS:
        sizes.append(len(mda.Universe(str(SRC / f"{p}.pdb")).trajectory))
    n = len(u.trajectory)
    assert n == sum(sizes), (n, sizes)
    ref = np.load(HERE / "_cluster_inertia_shaw" / "shape_axes.npy")
    assert len(ref) == n, (len(ref), n)
    ca = u.select_atoms("resid 1-114 and name CA")
    with mda.Writer(str(OUT / "shaw_all_combined.xtc"), u.atoms.n_atoms) as w:
        for ts in u.trajectory:
            w.write(u.atoms)
    check = [0, sizes[0] - 1, sizes[0], sizes[0] + sizes[1], n - 1]
    for i in check:
        u.trajectory[i]
        got = shape_axes(ca)
        print(f"frame {i}: shape axes {np.round(got, 4)} vs _cluster_inertia_shaw {np.round(ref[i], 4)}")
        assert np.allclose(got, ref[i], atol=2e-3), i
    src = np.repeat(PARTS, sizes)
    local = np.concatenate([np.arange(s) for s in sizes])
    np.savetxt(OUT / "frame_sources.csv", np.c_[np.arange(n), src, local], fmt="%s", delimiter=",",
               header="frame,force_field,frame_in_source", comments="")
    print(f"wrote {OUT} ({n} frames: {dict(zip(PARTS, sizes))})")


if __name__ == "__main__":
    main()
