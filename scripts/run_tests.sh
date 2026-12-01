#!/usr/bin/env bash
# Run the C++ and Python test suites with one terminal summary.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
if ! BUILD_DIR="$(cd "${BUILD_DIR}" 2>/dev/null && pwd)"; then
    echo "error: configure and build the project before running tests" >&2
    exit 1
fi
export CABVH_BIN="${BUILD_DIR}"

bold=''
green=''
red=''
reset=''
if [[ -t 1 && ${TERM:-dumb} != dumb && ! -v NO_COLOR ]]; then
    bold=$'\e[1m'
    green=$'\e[32m'
    red=$'\e[31m'
    reset=$'\e[0m'
fi

passed=0
failed=0
run_suite() {
    local name="$1"
    shift
    printf '\n%s=== %s ===%s\n' "${bold}" "${name}" "${reset}"
    if "$@"; then
        printf '%s[PASS]%s %s\n' "${green}" "${reset}" "${name}"
        passed=$((passed + 1))
    else
        printf '%s[FAIL]%s %s\n' "${red}" "${reset}" "${name}"
        failed=$((failed + 1))
    fi
}

run_suite "C++ tests" ctest --test-dir "${BUILD_DIR}" --output-on-failure --no-tests=error
run_suite "Python tests" python3 -m pytest -q "${ROOT_DIR}/tests"
printf '\n%sTest suites%s  %d passed | %d failed\n' "${bold}" "${reset}" "${passed}" "${failed}"
(( failed == 0 ))
