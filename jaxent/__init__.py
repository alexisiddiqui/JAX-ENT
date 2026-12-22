"""
JAX-ENT: JAX-based Ensemble Modeling and Optimization Toolkit

A Python library for ensemble-based modeling and optimization,
particularly focused on structural experimental and physics.
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("jaxent")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

# Re-export commonly used items from src for convenience
from jaxent.src.config.runtime import finalize_runtime_config, get_runtime_config

__all__ = ["__version__", "get_runtime_config", "finalize_runtime_config"]
