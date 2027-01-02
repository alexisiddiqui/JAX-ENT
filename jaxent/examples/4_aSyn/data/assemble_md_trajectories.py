"""Join the nine replicate trajectories of Tris-MD or Control-MD and cut the 0.25 / 0.5 us prefixes.

    python data/assemble_md_trajectories.py --condition tris|control --out-dir DIR [--md-dir data/_aSyn/<condition>_MD]

Writes DIR/<condition>_all_combined.xtc (the nine replicates in the order rod1-3, coil1-3, hairpin1-3) and
DIR/<condition>_all_combined_{0.25,0.5}us.xtc (from each replicate its first round(n * t / 1080 ns) frames, as
data/truncate_trajectories.sh). All six files come out byte for byte equal to the ones the chapter used, because each
is joined the way it was made:
  - Tris-MD 1.0 us: `gmx trjcat -cat` (cluster_aSyn.sh), which copies the frames: here the replicate files are
    concatenated byte for byte;
  - Control-MD 1.0 us (rebuilt with MDAnalysis in the 2026-11 repair, CONTROL_MD_PROVENANCE.md) and every prefix
    (truncate_trajectories.sh): read and rewritten frame by frame with MDAnalysis.
The difference matters: MDAnalysis stores the box as lengths and angles, so rewriting Tris-MD's triclinic box changes
its vectors in the last float digit, and that changes the BV contacts of about 18 % of the frames.
Existing outputs are refused.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import MDAnalysis as mda

HERE = Path(__file__).resolve().parent
TOTAL_NS = 1080
PREFIXES_NS = (250, 500)
# topology used to read the replicates: as truncate_trajectories.sh
TOPOLOGY = {"tris": "md_mol_center_coil.pdb", "control": "md.gro.pdb"}
# how the 1.0 us file was joined (see the docstring)
JOIN_FULL = {"tris": "bytes", "control": "mdanalysis"}


def replicates(md_dir: Path, condition: str) -> list[Path]:
    return [md_dir / f"{condition}_{start}_rep{i}_combined.xtc" for start in ("rod", "coil", "hairpin") for i in (1, 2, 3)]


def write(out: Path, top: Path, parts: list[tuple[Path, int | None]]) -> int:
    """Write the first n frames (None: all) of each part, in order, to out."""
    written = 0
    with mda.Writer(str(out), n_atoms=mda.Universe(str(top)).atoms.n_atoms) as w:
        for path, n in parts:
            u = mda.Universe(str(top), str(path))
            for _ in u.trajectory[:n]:
                w.write(u.atoms)
                written += 1
    return written


def concatenate(out: Path, parts: list[Path]) -> None:
    """Byte-for-byte concatenation (XTC frames are self-contained, as gmx trjcat -cat joins them)."""
    with open(out, "wb") as w:
        for path in parts:
            with open(path, "rb") as r:
                while chunk := r.read(1 << 24):
                    w.write(chunk)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=sorted(TOPOLOGY), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--md-dir", type=Path, default=None, help="default data/_aSyn/<condition>_MD")
    args = ap.parse_args(argv)
    md_dir = args.md_dir or HERE / "_aSyn" / f"{args.condition}_MD"
    top = md_dir / TOPOLOGY[args.condition]
    reps = replicates(md_dir, args.condition)
    missing = [str(p) for p in (top, *reps) if not p.is_file()]
    if missing:
        raise SystemExit("missing:\n  " + "\n  ".join(missing))
    outs = {None: args.out_dir / f"{args.condition}_all_combined.xtc"}
    outs.update({ns: args.out_dir / f"{args.condition}_all_combined_{ns / 1000:g}us.xtc" for ns in PREFIXES_NS})
    existing = [str(p) for p in outs.values() if p.exists()]
    if existing:
        raise SystemExit("refusing to overwrite:\n  " + "\n  ".join(existing))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    counts = [len(mda.Universe(str(top), str(p)).trajectory) for p in reps]
    print(f"{args.condition}: {len(reps)} replicates, {sum(counts)} frames ({counts})")
    for ns, out in outs.items():
        if ns is None and JOIN_FULL[args.condition] == "bytes":
            concatenate(out, reps)
            print(f"  {out.name}: {len(mda.Universe(str(top), str(out)).trajectory)} frames (bytes concatenated)")
            continue
        parts = [(p, None if ns is None else round(n * ns / TOTAL_NS)) for p, n in zip(reps, counts)]
        n = write(out, top, parts)
        print(f"  {out.name}: {n} frames")


if __name__ == "__main__":
    main()
