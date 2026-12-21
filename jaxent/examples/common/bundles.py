"""Reproducible data bundles for the example experiments.

Each example declares its bundles in ``<example>/bundle.yaml``::

    example: 1_IsoValidation_OMass
    bundles:
      inputs:                       # tier name
        version: 1
        description: ...
        gdrive_id: null             # Google Drive file id once uploaded (Zenodo later)
        sha256: null                # sha256 of the released tarball, filled in by `pack --record`
        paths:                      # example-relative files or directories (symlinks are followed)
          - fitting/jaxENT/_self_consistent_iso/fit_features
        root: example               # optional: 'repo' makes paths repository-root relative (default: example dir)
        notes: ...                  # provenance that is not reconstructible from the paths

A tarball ``<example>-<tier>-v<version>.tar.gz`` holds the paths relative to the example directory plus
``MANIFEST.sha256`` (sha256 per file) and ``bundle.json`` (the tier spec, file count, size). Packing is
deterministic: the same input files give a byte-identical tarball.

    python -m jaxent.examples.common.bundles pack   1_IsoValidation_OMass inputs --source <tree> [--source <tree2>] --out <dir> [--record]
    python -m jaxent.examples.common.bundles unpack 1_IsoValidation_OMass inputs --dest <tree> [--tarball <file>]
    python -m jaxent.examples.common.bundles verify 1_IsoValidation_OMass inputs --root <tree>

``<tree>`` is a repository root (the directory holding ``jaxent/``); paths resolve under
``<tree>/jaxent/examples/<example>``. ``unpack`` without ``--tarball`` downloads ``gdrive_id`` with gdown.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import yaml

EXAMPLES = Path(__file__).resolve().parents[1]
MANIFEST = "MANIFEST.sha256"
META = "bundle.json"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def spec_path(example: str) -> Path:
    return EXAMPLES / example / "bundle.yaml"


def load_tier(example: str, tier: str) -> dict:
    spec = yaml.safe_load(spec_path(example).read_text())
    if spec.get("example") != example:
        raise ValueError(f"{spec_path(example)}: example is {spec.get('example')!r}, expected {example!r}")
    try:
        return spec["bundles"][tier]
    except KeyError:
        raise SystemExit(f"{example}: no bundle tier {tier!r} (have {sorted(spec['bundles'])})") from None


def tarball_name(example: str, tier: str, spec: dict) -> str:
    return f"{example}-{tier}-v{spec['version']}.tar.gz"


def example_root(tree: Path, example: str, spec: dict | None = None) -> Path:
    """Directory the tier's paths are relative to: the example dir, or the repository root for ``root: repo``."""
    if spec is not None and spec.get("root", "example") == "repo":
        return Path(tree).resolve()
    if spec is not None and spec.get("root", "example") != "example":
        raise ValueError(f"bundle root must be 'example' or 'repo', got {spec['root']!r}")
    return Path(tree).resolve() / "jaxent" / "examples" / example


def collect(roots: Path | list[Path], paths: list[str]) -> dict[Path, Path]:
    """{example-relative file: example root it comes from}. Each declared path is taken from the first root that
    has it; symlinks are followed; a path missing from every root is an error."""
    roots = [roots] if isinstance(roots, Path) else list(roots)
    files, missing = {}, []
    for rel in paths:
        root = next((r for r in roots if (r / rel).exists()), None)
        if root is None:
            missing.append(rel)
            continue
        p = root / rel
        found = sorted(f.relative_to(root) for f in p.rglob("*") if f.is_file()) if p.is_dir() else [Path(rel)]
        for f in found:
            if f in files:
                raise SystemExit(f"{f} is covered by two declared paths")
            files[f] = root
    if missing:
        raise SystemExit("missing under " + ", ".join(map(str, roots)) + ":\n  " + "\n  ".join(missing))
    return dict(sorted(files.items()))


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), 0, 0o644
    tar.addfile(info, io.BytesIO(data))


def pack(example: str, tier: str, sources: list[Path], out: Path, record: bool = False) -> Path:
    spec = load_tier(example, tier)
    roots = [example_root(s, example, spec) for s in sources]
    files = collect(roots, spec["paths"])
    out.mkdir(parents=True, exist_ok=True)
    target = out / tarball_name(example, tier, spec)
    manifest = "".join(f"{sha256(root / f)}  {f.as_posix()}\n" for f, root in files.items())
    meta = dict(example=example, tier=tier, spec=spec, n_files=len(files),
                bytes=sum((root / f).stat().st_size for f, root in files.items()))
    # no packing time or source paths in the tarball: identical inputs give an identical sha256
    # deterministic member order, owners and mtimes so an unchanged input set gives an identical tar stream
    with open(target, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        _add_bytes(tar, MANIFEST, manifest.encode())
        _add_bytes(tar, META, (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
        for f, root in files.items():
            info = tar.gettarinfo(str(root / f), arcname=f.as_posix())
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with open(root / f, "rb") as fh:
                tar.addfile(info, fh)
    digest = sha256(target)
    print(f"{target}  {len(files)} files, {meta['bytes'] / 1e6:.1f} MB raw, {target.stat().st_size / 1e6:.1f} MB packed")
    print(f"sha256 {digest}")
    if record:
        text = spec_path(example).read_text()
        doc = yaml.safe_load(text)
        doc["bundles"][tier]["sha256"] = digest
        spec_path(example).write_text(yaml.safe_dump(doc, sort_keys=False, width=110))
        print(f"recorded sha256 in {spec_path(example)}")
    return target


def download(spec: dict, example: str, tier: str, dest: Path) -> Path:
    if not spec.get("gdrive_id"):
        raise SystemExit(f"{example} {tier}: no gdrive_id in bundle.yaml; pass --tarball")
    import gdown
    target = dest / tarball_name(example, tier, spec)
    if not target.exists():
        dest.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if gdown.download(id=spec["gdrive_id"], output=str(partial), quiet=False) is None:
            partial.unlink(missing_ok=True)
            raise SystemExit(f"{example} {tier}: download of gdrive_id {spec['gdrive_id']} failed")
        partial.rename(target)
    return target


def _safe_members(tar: tarfile.TarFile, root: Path):
    root = root.resolve()
    for m in tar.getmembers():
        if m.name in (MANIFEST, META):
            continue
        if not (m.isfile() or m.isdir()) or (root / m.name).resolve().is_relative_to(root) is False:
            raise SystemExit(f"refusing unsafe tar member {m.name!r}")
        yield m


def unpack(example: str, tier: str, dest: Path, tarball: Path | None = None, download_dir: Path | None = None) -> None:
    spec = load_tier(example, tier)
    root = example_root(dest, example, spec)
    if tarball is None:
        tarball = download(spec, example, tier, Path(download_dir or root))
    if spec.get("sha256"):
        got = sha256(tarball)
        if got != spec["sha256"]:
            raise SystemExit(f"{tarball}: sha256 {got} != bundle.yaml {spec['sha256']}")
    with tarfile.open(tarball, "r:gz") as tar:
        manifest = tar.extractfile(MANIFEST).read().decode()
        members = list(_safe_members(tar, root))
        if hasattr(tarfile, "data_filter"):   # Python >= 3.12: also reject links/devices/absolute names
            tar.extractall(root, members=members, filter="data")
        else:
            tar.extractall(root, members=members)
    (root / f".bundle-{tier}.sha256").write_text(manifest)
    bad = check(root, manifest)
    if bad:
        raise SystemExit(f"{len(bad)} files fail verification after unpack: {bad[:5]}")
    print(f"unpacked {tarball.name} into {root}: {manifest.count(chr(10))} files verified")


def check(root: Path, manifest: str) -> list[str]:
    bad = []
    for line in manifest.splitlines():
        digest, rel = line.split("  ", 1)
        p = root / rel
        if not p.is_file() or sha256(p) != digest:
            bad.append(rel)
    return bad


def verify(example: str, tier: str, root_tree: Path) -> bool:
    """Check an unpacked (or source) tree against the tier: every declared path present, and, if the tree was
    unpacked, every file matching the stored manifest."""
    spec = load_tier(example, tier)
    root = example_root(root_tree, example, spec)
    collect(root, spec["paths"])
    stored = root / f".bundle-{tier}.sha256"
    if stored.exists():
        bad = check(root, stored.read_text())
        print(f"{example} {tier}: {'OK' if not bad else f'{len(bad)} files differ, e.g. {bad[:5]}'}")
        return not bad
    print(f"{example} {tier}: all declared paths present (no unpack manifest to check hashes against)")
    return True


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("pack", "unpack", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("example")
        p.add_argument("tier")
        if cmd == "pack":
            p.add_argument("--source", type=Path, action="append", required=True,
                           help="repository root holding the data; repeat to search several trees in order")
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--record", action="store_true", help="write the tarball sha256 into bundle.yaml")
        elif cmd == "unpack":
            p.add_argument("--dest", type=Path, required=True, help="repository root to unpack into")
            p.add_argument("--tarball", type=Path)
            p.add_argument("--download-dir", type=Path)
        else:
            p.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        pack(a.example, a.tier, a.source, a.out, a.record)
    elif a.cmd == "unpack":
        unpack(a.example, a.tier, a.dest, a.tarball, a.download_dir)
    else:
        sys.exit(0 if verify(a.example, a.tier, a.root) else 1)


if __name__ == "__main__":
    main()
