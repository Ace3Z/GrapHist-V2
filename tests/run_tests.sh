#!/usr/bin/env bash
# Test runner. Default is the fast tier: no data, no GPU, no training.
#
#   bash tests/run_tests.sh              # fast tier, seconds
#   bash tests/run_tests.sh slow         # only the slow tier: real pre-training on synthetic data
#   bash tests/run_tests.sh all          # everything available
#   GRAPHIST_CHECKPOINT=/path/to.pt bash tests/run_tests.sh
#
# Tests whose prerequisites are absent skip rather than fail, so a fresh clone
# with no data and no checkpoint still reports green.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

TIER="${1:-fast}"
case "${TIER}" in
    fast) MARK="fast" ;;
    slow) MARK="slow" ;;
    all)  MARK="" ;;
    *) echo "usage: bash tests/run_tests.sh [fast|slow|all]" >&2; exit 1 ;;
esac

PY="${PY:-python}"
command -v "${PY}" >/dev/null 2>&1 || { echo "[ERROR] ${PY} not on PATH" >&2; exit 1; }
"${PY}" -c "import pytest" 2>/dev/null || {
    echo "[ERROR] pytest not installed in this environment." >&2
    echo "        conda env create -f env.yaml && conda activate graphist" >&2
    exit 1
}

echo "================================================================"
echo " GrapHist test suite"
echo "================================================================"
echo "  repo   ${REPO_ROOT}"
echo "  tier   ${TIER}"
"${PY}" - <<'PY'
import importlib
try:
    import torch
    print(f"  torch  {torch.__version__}  cuda={torch.cuda.is_available()}")
except Exception as e:
    print(f"  torch  unavailable ({type(e).__name__})")
PY
echo

ARGS=(-q --no-header -p no:cacheprovider tests/)
[ -n "${MARK}" ] && ARGS+=(-m "${MARK}")
[ -n "${PYTEST_EXTRA:-}" ] && ARGS+=(${PYTEST_EXTRA})

"${PY}" -m pytest "${ARGS[@]}"
rc=$?

echo
if [ "${rc}" -eq 0 ]; then
    echo "PASS"
else
    echo "FAIL (exit ${rc})"
fi
exit "${rc}"
