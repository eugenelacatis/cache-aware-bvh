#!/usr/bin/env bash
# Sweep stock/compact and repeat heavy pairs, or time all sibling layouts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RAY_COUNT=1000000 VERIFY_RAYS=32768 NCU_CLOCK_CONTROL=base
heavy="dragon_2x2x2 sponza_4x4x2"
case "${1:-}" in
    "")
        export PAIR_ONLY=1
        count=5
        heavy+=" dragon_3x3x2"
        scenes="sponza sponza_2x1x1 sponza_3x1x1 sponza_2x2x1"
        scenes+=" dragon dragon_2x1x1 dragon_2x2x1 dragon_3x2x1 dragon_3x2x2 ${heavy}"
        case "${RUN_NCU:-1}" in
            0) tag=${STUDY_TAG:-rtx5070-study}/timing ;;
            1) tag=${STUDY_TAG:-rtx5070-study}/profiled ;;
            *) echo "RUN_NCU must be 0 or 1" >&2; exit 1 ;;
        esac
        ;;
    --siblings)
        export PAIR_ONLY=0 RUN_NCU=0
        count=3
        scenes="${heavy}"
        tag=${STUDY_TAG:-rtx5070-study}/siblings
        ;;
    *) echo "Usage: $0 [--siblings]" >&2; exit 1 ;;
esac

# Serialize both modes on this GPU and keep the original #14 results separate.
mkdir -p "${ROOT}/results/${tag}"
exec 8<"${ROOT}/results"
flock 8
out="${ROOT}/results/${tag}"
rm -f "${out}/complete"
for ((pass=1; pass<=count; pass++)); do
    echo "=== RTX 5070 study, pass ${pass}/${count} ==="
    SCENES="${scenes}" COMPACT_FIRST=$(( PAIR_ONLY && pass % 2 == 0 )) \
        "${ROOT}/scripts/run_5070_method.sh" "${tag}/pass-${pass}"
    scenes="${heavy}"
done
touch "${out}/complete"
echo "Finished all ${count} passes in ${out}"
