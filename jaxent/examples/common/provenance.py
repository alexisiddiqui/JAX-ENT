"""Run provenance for example manifests: command line, environment and code version.

    from jaxent.examples.common.provenance import provenance
    manifest["provenance"] = provenance(REPO)

The git state is recorded when the code runs from a git checkout. An installed or exported tree has no git
metadata, so the jaxent version, its install source (pip's direct_url.json) and the package versions are recorded
as well; the code hashes that the runners already store pin the exact code either way.

    python -m jaxent.examples.common.provenance [repo]   # print the record as JSON
"""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ("jaxent", "jax", "jaxlib", "optax", "numpy", "scipy", "pandas", "MDAnalysis")


def git_state(repo) -> dict | None:
    """{'head', 'dirty'} of the checkout holding `repo`, or None outside a git checkout.

    `dirty` counts changes to tracked files only: unpacked data bundles and run outputs are untracked.
    """
    try:
        run = dict(cwd=str(repo), text=True, stderr=subprocess.DEVNULL)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], **run).strip()
        status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], **run)
        return dict(head=head, dirty=bool(status.strip()))
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def install_source() -> dict | None:
    """pip/uv's direct_url.json for jaxent (local path or VCS commit it was installed from), if any."""
    try:
        text = metadata.distribution("jaxent").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    return json.loads(text) if text else None


def provenance(repo=None) -> dict:
    """Everything needed to say which code and environment produced a run."""
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[3]
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        argv=list(sys.argv),
        python=platform.python_version(),
        platform=platform.platform(),
        packages=package_versions(),
        jaxent_install=install_source(),
        git=git_state(repo),
    )


if __name__ == "__main__":
    print(json.dumps(provenance(sys.argv[1] if len(sys.argv) > 1 else None), indent=2))
