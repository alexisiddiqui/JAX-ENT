"""End-to-end example tests run only when selected: pytest jaxent/tests/e2e -m e2e_smoke, -m e2e_splits, -m e2e_features,
-m e2e_figures or -m e2e_full."""
import pytest

E2E_MARKERS = ("e2e_smoke", "e2e_splits", "e2e_features", "e2e_figures", "e2e_full")


def pytest_collection_modifyitems(config, items):
    if any(m in (config.getoption("markexpr") or "") for m in E2E_MARKERS):
        return
    skip = pytest.mark.skip(reason="end-to-end test: select it with -m e2e_smoke, -m e2e_splits, -m e2e_features, -m e2e_figures or -m e2e_full")
    for item in items:
        if any(item.get_closest_marker(m) for m in E2E_MARKERS):
            item.add_marker(skip)
