#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner Template (`a5_2die_reprofile_ab`): Parameterized Atlas A5 2-Die Re-Profile A/B Runner.
# Clean-slate template: populate model launch & benchmark commands for your target workload.
set -euo pipefail
SPEC_JSON="${1:?Usage: a5_2die_reprofile_ab.sh <run_spec.json>}"
LAB_ROOT="${LAB_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"
python3 -m infer_rsi.cli ops verify-spec "$SPEC_JSON" --script-id a5_2die_reprofile_ab --repo-root "$LAB_ROOT"
export TASK_QUEUE_ENABLE=1
: "${MM_WARMUP_PER_PREFILL:=2}"
# Template args: --mm-warmup-per-prefill "${MM_WARMUP_PER_PREFILL}" --mm-warmup-target-url "${MM_WARMUP_TARGET_URL:-http://127.0.0.1:8000}"
EFF_ENV_LINE="EFFECTIVE_ENV script=a5_2die_reprofile_ab spec=${SPEC_JSON} mm_warm=${MM_WARMUP_PER_PREFILL}"
echo "$EFF_ENV_LINE"
if [ "${DRY_RUN:-1}" = "1" ]; then
  echo "[CLEAN_SLATE_TEMPLATE] Populate vllm serve + cc_stage_score invocation for your target hardware."
  exit 0
fi
echo "Populate concrete launch commands in a5_2die_reprofile_ab.sh before setting DRY_RUN=0" >&2
exit 2
