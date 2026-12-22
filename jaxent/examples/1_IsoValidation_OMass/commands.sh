#!/usr/bin/env bash
if [[ "${1:-}" == "omc-hybrid-strength" ]]; then
    shift
    ISO_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    cd "$ISO_REPO_ROOT" || exit 1
    exec "$ISO_REPO_ROOT/.venv/bin/python" -m jaxent.examples.1_IsoValidation_OMass.analysis.omc_hybrid_strength "$@"
fi
if [[ "${1:-}" == "omc-hybrid-narrow" ]]; then
    shift
    ISO_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    cd "$ISO_REPO_ROOT" || exit 1
    exec "$ISO_REPO_ROOT/.venv/bin/python" -m jaxent.examples.1_IsoValidation_OMass.analysis.omc_hybrid_narrow "$@"
fi
if [[ "${1:-}" == "omc-hybrid-control" ]]; then
    shift
    ISO_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    cd "$ISO_REPO_ROOT" || exit 1
    exec "$ISO_REPO_ROOT/.venv/bin/python" -m jaxent.examples.1_IsoValidation_OMass.analysis.omc_hybrid_control "$@"
fi
# OMC launchers. The earlier sequential workflow is on the archive branch; see REPRODUCE.md for the TeaA pipeline.
if [[ "${1:-}" == "omc-control" ]]; then
    shift
    ISO_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    cd "$ISO_REPO_ROOT" || exit 1
    exec "$ISO_REPO_ROOT/.venv/bin/python" -m jaxent.examples.1_IsoValidation_OMass.analysis.omc_control "$@"
fi
echo "usage: commands.sh {omc-control|omc-hybrid-control|omc-hybrid-narrow|omc-hybrid-strength} [args]" >&2
exit 2
