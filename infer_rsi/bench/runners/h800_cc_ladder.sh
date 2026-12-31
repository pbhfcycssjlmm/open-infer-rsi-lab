#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner (`h800_cc_ladder`): Parameterized NVIDIA H800 CC-Bench v2.1 / MME Runner.
# Supports DP8 (`dp8`), NixlConnector PD (`pd_5p3d`, `pd_4p4d`, `pd_6p2d`, `pd_2p2d`), and `standalone_1die`.
# Driven strictly by an archived JSON Run-Spec (zero ad-hoc launch scripts).
set -euo pipefail
SPEC_JSON="${1:?Usage: h800_cc_ladder.sh <run_spec.json>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="${LAB_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"
python3 -m infer_rsi.cli ops verify-spec "$SPEC_JSON" --script-id h800_cc_ladder --repo-root "$LAB_ROOT"

eval "$(python3 - "$SPEC_JSON" <<'PY'
import json, os, shlex, sys
s = json.load(open(sys.argv[1]))
keys = (
    "run_id","mode","preset","img","git_sha","devs","gpu_ids","port","base_port",
    "nixl_side_channel_base_port","sched_policy","rs_mode","rs_bin","model_dir",
    "served_model","quantization","kv_cache_dtype","kv_role_mode","unified_cudagraph",
    "stagger_boot_mode","gpu_memory_utilization","max_model_len","prefill_mbt",
    "decode_mbt","prefill_max_seqs","decode_max_seqs","disable_mtp","speculative_tokens",
    "auto_sjf_priority","auto_rebind","swing_count","auto_rebind_min_p","auto_rebind_min_d",
    "auto_rebind_d_reqs","auto_rebind_sustain_ticks","auto_rebind_cooldown",
    "prefill_affinity_max_slack","decode_tpot_slo_ms","cache_dir","out_dir","archive_dir",
    "topology","bench_mode","stage_label","ccv2_requests","ccv2_concurrency",
    "ccv2_concurrency_per_die","ccv2_rounds","ccv2_warmup","mm_warmup_per_prefill",
    "mm_payload_order","mooncake_trace","auto_saturation_probe","subsets"
)
for k in keys:
    env_k = k.upper()
    raw = s.get(k, None)
    if isinstance(raw, bool):
        v = "1" if raw else "0"
    elif raw is not None and str(raw) != "":
        v = str(raw)
    else:
        v = os.environ.get(env_k, "")
    print(f"{env_k}={shlex.quote(v)}")
PY
)"

if [ "${PRESET:-}" = "h800_5p3d_champion" ]; then
  : "${MODE:=pd_5p3d}"
  : "${TOPOLOGY:=5P+3D_Nixl}"
  : "${KV_ROLE_MODE:=kv_both}"
  : "${UNIFIED_CUDAGRAPH:=1}"
  : "${PREFILL_MBT:=8192}"
  : "${DECODE_MBT:=4096}"
  : "${PREFILL_MAX_SEQS:=64}"
  : "${DECODE_MAX_SEQS:=64}"
  : "${GPU_MEMORY_UTILIZATION:=0.90}"
  : "${MAX_MODEL_LEN:=32768}"
  : "${DISABLE_MTP:=1}"
  : "${SPECULATIVE_TOKENS:=0}"
  : "${AUTO_SJF_PRIORITY:=1}"
  : "${AUTO_REBIND:=0}"
  : "${RS_MODE:=rust_sr_bring}"
  : "${PREFILL_AFFINITY_MAX_SLACK:=4}"
  : "${MM_PAYLOAD_ORDER:=image-first}"
  : "${DECODE_TPOT_SLO_MS:=25.0}"
  : "${AUTO_REBIND_COOLDOWN:=8}"
  : "${AUTO_REBIND_D_REQS:=36}"
elif [ "${PRESET:-}" = "h800_dp8_champion" ]; then
  : "${MODE:=dp8}"
  : "${TOPOLOGY:=DP8_EP8}"
  : "${PREFILL_MBT:=8192}"
  : "${DECODE_MBT:=8192}"
  : "${DECODE_MAX_SEQS:=128}"
  : "${GPU_MEMORY_UTILIZATION:=0.90}"
  : "${MAX_MODEL_LEN:=32768}"
  : "${DISABLE_MTP:=1}"
  : "${SPECULATIVE_TOKENS:=0}"
elif [ -n "${PRESET:-}" ]; then
  echo "ABORT: unknown PRESET=${PRESET}" >&2
  exit 2
fi

: "${MODE:=pd_5p3d}"
: "${BENCH_MODE:=cc_v2}"
: "${SERVED_MODEL:=qwen4-35b-a3b}"
: "${MAX_MODEL_LEN:=32768}"
: "${GPU_MEMORY_UTILIZATION:=0.90}"
: "${KV_ROLE_MODE:=kv_both}"
: "${UNIFIED_CUDAGRAPH:=1}"
: "${STAGGER_BOOT_MODE:=first}"
: "${RS_MODE:=rust_sr_bring}"
: "${PORT:=22998}"
: "${BASE_PORT:=22500}"
: "${NIXL_SIDE_CHANNEL_BASE_PORT:=5560}"
: "${MM_WARMUP_PER_PREFILL:=2}"
: "${MM_PAYLOAD_ORDER:=text-first}"
: "${PREFILL_MBT:=8192}"
: "${DECODE_MBT:=4096}"
: "${PREFILL_MAX_SEQS:=64}"
: "${DECODE_MAX_SEQS:=64}"
: "${DISABLE_MTP:=1}"
: "${SPECULATIVE_TOKENS:=0}"
: "${AUTO_REBIND:=0}"
: "${AUTO_SJF_PRIORITY:=0}"
: "${GIT_SHA:=unknown}"

case "$MODE" in
  standalone_1die) EXPECTED_GPUS=1; DEFAULT_DEVS="0"; DEFAULT_TOPO="1GPU_TP1" ;;
  pd_2p2d) EXPECTED_GPUS=4; DEFAULT_DEVS="0,1,2,3"; DEFAULT_TOPO="2P+2D_Nixl" ;;
  pd_4p4d) EXPECTED_GPUS=8; DEFAULT_DEVS="0,1,2,3,4,5,6,7"; DEFAULT_TOPO="4P+4D_Nixl" ;;
  pd_5p3d) EXPECTED_GPUS=8; DEFAULT_DEVS="0,1,2,3,4,5,6,7"; DEFAULT_TOPO="5P+3D_Nixl" ;;
  pd_6p2d) EXPECTED_GPUS=8; DEFAULT_DEVS="0,1,2,3,4,5,6,7"; DEFAULT_TOPO="6P+2D_Nixl" ;;
  dp8) EXPECTED_GPUS=8; DEFAULT_DEVS="0,1,2,3,4,5,6,7"; DEFAULT_TOPO="DP8_EP8" ;;
  *) echo "ABORT: unsupported MODE=${MODE} (expected dp8|pd_5p3d|pd_4p4d|pd_6p2d|pd_2p2d|standalone_1die)" >&2; exit 2 ;;
esac
: "${DEVS:=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-$DEFAULT_DEVS}}}"
: "${GPU_IDS:=$DEVS}"
: "${TOPOLOGY:=$DEFAULT_TOPO}"

IS_PD_MODE=0
case "$MODE" in pd_*) IS_PD_MODE=1 ;; esac

[[ -n "${RUN_ID:-}" && "$RUN_ID" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "ABORT: invalid or missing RUN_ID=${RUN_ID:-}" >&2; exit 2; }
[[ "$BENCH_MODE" =~ ^(cc_v2|mme|gpu_fair_sweep)$ ]] || { echo "ABORT: unsupported BENCH_MODE=${BENCH_MODE}" >&2; exit 2; }
[[ "$KV_ROLE_MODE" =~ ^(kv_both|split)$ ]] || { echo "ABORT: unsupported KV_ROLE_MODE=${KV_ROLE_MODE}" >&2; exit 2; }
[[ "$STAGGER_BOOT_MODE" =~ ^(first|serial|parallel)$ ]] || { echo "ABORT: unsupported STAGGER_BOOT_MODE=${STAGGER_BOOT_MODE}" >&2; exit 2; }
[[ "$MM_WARMUP_PER_PREFILL" =~ ^[0-9]+$ ]] || { echo "ABORT: MM_WARMUP_PER_PREFILL must be non-negative int (got ${MM_WARMUP_PER_PREFILL})" >&2; exit 2; }
[[ "$MM_PAYLOAD_ORDER" =~ ^(text-first|image-first)$ ]] || { echo "ABORT: unsupported MM_PAYLOAD_ORDER=${MM_PAYLOAD_ORDER} (expected text-first|image-first)" >&2; exit 2; }
[[ "$PORT" =~ ^[0-9]+$ && "$BASE_PORT" =~ ^[0-9]+$ && "$NIXL_SIDE_CHANNEL_BASE_PORT" =~ ^[0-9]+$ ]] || { echo "ABORT: ports must be numeric" >&2; exit 2; }
[[ "$DEVS" =~ ^[0-9]+(,[0-9]+)*$ && "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "ABORT: invalid DEVS=${DEVS} or GPU_IDS=${GPU_IDS}" >&2; exit 2; }
IFS="," read -r -a _DEV_CHECK <<< "$DEVS"
[ "${#_DEV_CHECK[@]}" -eq "$EXPECTED_GPUS" ] || { echo "ABORT: MODE=${MODE} requires ${EXPECTED_GPUS} GPUs, got ${#_DEV_CHECK[@]} (${DEVS})" >&2; exit 2; }
_UNIQ_GPUS="$(printf '%s\n' "${_DEV_CHECK[@]}" | sort -u | wc -l | tr -d ' ')"
[ "$_UNIQ_GPUS" -eq "$EXPECTED_GPUS" ] || { echo "ABORT: duplicate GPU IDs in DEVS=${DEVS}" >&2; exit 2; }
for _req_var in IMG MODEL_DIR OUT_DIR CACHE_DIR ARCHIVE_DIR; do
  [ -n "${!_req_var:-}" ] || { echo "ABORT: missing required spec field ${_req_var}" >&2; exit 2; }
done
if [ "$IS_PD_MODE" -eq 1 ]; then
  [[ "$RS_MODE" =~ ^(rust_sr_bring|rust_stock)$ ]] || { echo "ABORT: unsupported RS_MODE=${RS_MODE} (expected rust_sr_bring|rust_stock)" >&2; exit 2; }
  [ -n "${RS_BIN:-}" ] || { echo "ABORT: missing required RS_BIN for PD mode ${MODE}" >&2; exit 2; }
fi

DOCKER="${CONTAINER_CLI:-$(command -v docker || command -v nerdctl || echo docker)}"
CNAME="ccbench-h800-${RUN_ID}"
RS_PID=""
CONTAINER_STARTED=0
RUN_START_EPOCH="$(date +%s)"
cleanup() {
  if [ -n "${RS_PID:-}" ] && kill -0 "$RS_PID" 2>/dev/null; then
    kill "$RS_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$RS_PID" 2>/dev/null || true
  fi
  if [ "${CONTAINER_STARTED:-0}" -eq 1 ]; then
    "$DOCKER" stop -t 15 "$CNAME" >/dev/null 2>&1 || true
    "$DOCKER" rm -f "$CNAME" >/dev/null 2>&1 || true
    python3 - "$RUN_START_EPOCH" <<'PYCLEAN' 2>/dev/null || true
import glob, os, sys
t0 = int(sys.argv[1]) - 5
in_use = set()
if os.path.isdir("/proc"):
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/maps") as f:
                for ln in f:
                    if "/dev/shm/vllm_ec_" in ln:
                        in_use.add(ln.split("/dev/shm/", 1)[1].strip().split()[0])
        except Exception:
            pass
for p in glob.glob("/dev/shm/vllm_ec_*.mmap"):
    try:
        if os.path.basename(p) not in in_use and os.path.getmtime(p) >= t0:
            os.unlink(p)
    except Exception:
        pass
PYCLEAN
    echo "CLEANED_${CNAME}_OK $(date -Is)"
  fi
}
_RSI_T0="$(date +%s)"
trap '_rsi_rc=$?; _rsi_dt=$(( ($(date +%s) - _RSI_T0) * 1000 )); python3 -m infer_rsi.ops.tool_kb_profiler record --tool h800_cc_ladder --exit-code "$_rsi_rc" --duration-ms "$_rsi_dt" >/dev/null 2>&1 || true; cleanup' EXIT

GPU_CHECK_RETRIES="${GPU_CHECK_RETRIES:-5}"
GPU_CHECK_SLEEP_S="${GPU_CHECK_SLEEP_S:-3}"
for try in $(seq 1 "$GPU_CHECK_RETRIES"); do
  if python3 - "$GPU_IDS" <<'PYGPU'
import subprocess, sys
wanted = [x.strip() for x in sys.argv[1].split(",") if x.strip()]
try:
    g_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True, stderr=subprocess.PIPE, timeout=10,
    )
    a_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
        text=True, stderr=subprocess.PIPE, timeout=10,
    )
except Exception as exc:
    print(f"nvidia-smi query failed: {exc}", file=sys.stderr)
    sys.exit(1)
idx_to_uuid = {}
for ln in g_out.splitlines():
    parts = [p.strip() for p in ln.split(",")]
    if len(parts) >= 2:
        idx_to_uuid[parts[0]] = parts[1]
missing = [g for g in wanted if g not in idx_to_uuid]
if missing:
    print(f"requested GPU indices missing from nvidia-smi: {missing}", file=sys.stderr)
    sys.exit(1)
uuid_to_idx = {idx_to_uuid[g]: g for g in wanted}
busy = []
for ln in a_out.splitlines():
    parts = [p.strip() for p in ln.split(",")]
    if len(parts) >= 2 and parts[0] in uuid_to_idx and parts[1].isdigit():
        proc = parts[2] if len(parts) >= 3 else "compute"
        busy.append(f"gpu{uuid_to_idx[parts[0]]}:pid={parts[1]}({proc})")
if busy:
    print(f"target GPUs busy with active compute processes: {', '.join(busy)}", file=sys.stderr)
    sys.exit(1)
PYGPU
  then
    break
  fi
  [ "$try" -eq "$GPU_CHECK_RETRIES" ] && { echo "ABORT: H800 GPUs ${GPU_IDS} busy or unavailable after ${GPU_CHECK_RETRIES} retries (polite guard: never kills foreign processes)" >&2; exit 1; }
  sleep "$GPU_CHECK_SLEEP_S"
done

mkdir -p "$OUT_DIR" "$CACHE_DIR" "$ARCHIVE_DIR"
cp -f "$SPEC_JSON" "$OUT_DIR/${RUN_ID}_spec.json"
EFF_ENV_LINE="EFFECTIVE_ENV preset=${PRESET:-none} mode=${MODE} topo=${TOPOLOGY} devs=${DEVS} kv_role=${KV_ROLE_MODE} ucg=${UNIFIED_CUDAGRAPH} stagger=${STAGGER_BOOT_MODE} p_mbt=${PREFILL_MBT} d_mbt=${DECODE_MBT} p_mns=${PREFILL_MAX_SEQS} d_mns=${DECODE_MAX_SEQS} gmu=${GPU_MEMORY_UTILIZATION} max_len=${MAX_MODEL_LEN} quant=${QUANTIZATION:-auto} kvd=${KV_CACHE_DTYPE:-auto} dis_mtp=${DISABLE_MTP} spec_tok=${SPECULATIVE_TOKENS} rs_mode=${RS_MODE} sjf=${AUTO_SJF_PRIORITY} auto_rebind=${AUTO_REBIND} swing=${SWING_COUNT:-auto} mm_warm=${MM_WARMUP_PER_PREFILL} mm_order=${MM_PAYLOAD_ORDER}"
echo "$EFF_ENV_LINE"
printf '%s\n' "$EFF_ENV_LINE" > "$OUT_DIR/${RUN_ID}_effective_env.txt"

CONTAINER_STARTED=1
"$DOCKER" stop -t 15 "$CNAME" >/dev/null 2>&1 || true
"$DOCKER" rm -f "$CNAME" >/dev/null 2>&1 || true
"$DOCKER" run -d --name "$CNAME" --gpus "\"device=${DEVS}\"" --net=host --ipc=host --shm-size=64g \
  -v "$MODEL_DIR":/models/qwen4:ro -v "$OUT_DIR":/run_out -v "$CACHE_DIR":/local_cache \
  -v "$LAB_ROOT":/lab_root:ro \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

"$DOCKER" exec -e MODE="$MODE" -e RUN_ID="$RUN_ID" -e PORT="$PORT" -e BASE_PORT="$BASE_PORT" \
  -e EXPECTED_GPUS="$EXPECTED_GPUS" -e NIXL_SIDE_CHANNEL_BASE_PORT="$NIXL_SIDE_CHANNEL_BASE_PORT" \
  -e SERVED_MODEL="$SERVED_MODEL" -e SCHED_POLICY="${SCHED_POLICY:-}" \
  -e QUANTIZATION="${QUANTIZATION:-}" -e KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}" \
  -e KV_ROLE_MODE="$KV_ROLE_MODE" -e UNIFIED_CUDAGRAPH="$UNIFIED_CUDAGRAPH" \
  -e STAGGER_BOOT_MODE="$STAGGER_BOOT_MODE" -e GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION" \
  -e MAX_MODEL_LEN="$MAX_MODEL_LEN" -e PREFILL_MBT="$PREFILL_MBT" -e DECODE_MBT="$DECODE_MBT" \
  -e PREFILL_MAX_SEQS="$PREFILL_MAX_SEQS" -e DECODE_MAX_SEQS="$DECODE_MAX_SEQS" \
  -e DISABLE_MTP="$DISABLE_MTP" -e SPECULATIVE_TOKENS="$SPECULATIVE_TOKENS" \
  -e AUTO_REBIND="$AUTO_REBIND" -e SWING_COUNT="${SWING_COUNT:-}" \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" -e TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}" \
  "$CNAME" bash -lc '
set -euo pipefail
unset ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export UCX_RCACHE_MAX_UNRELEASED=1024 VLLM_SSM_CONV_STATE_LAYOUT=DS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR=/local_cache/triton TORCHINDUCTOR_CACHE_DIR=/local_cache/inductor VLLM_CACHE_ROOT=/local_cache/vllm
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"

POL=""; [ -n "${SCHED_POLICY:-}" ] && POL="--scheduling-policy ${SCHED_POLICY}"
Q_ARG=""; [ -n "${QUANTIZATION:-}" ] && [ "${QUANTIZATION}" != "auto" ] && Q_ARG="--quantization ${QUANTIZATION}"
KVD_ARG=""; [ -n "${KV_CACHE_DTYPE:-}" ] && [ "${KV_CACHE_DTYPE}" != "auto" ] && KVD_ARG="--kv-cache-dtype ${KV_CACHE_DTYPE}"
MTP_ARG=""
if [ "${DISABLE_MTP:-1}" != "1" ] && [ "${SPECULATIVE_TOKENS:-0}" != "0" ]; then
  MTP_ARG="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${SPECULATIVE_TOKENS}}"
fi
COMMON="--trust-remote-code --max-model-len ${MAX_MODEL_LEN} --enable-chunked-prefill --enable-prefix-caching --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} ${Q_ARG} ${KVD_ARG} ${MTP_ARG} ${POL}"
CG_FULL="--compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}"

wait_one_port() {
  local p="$1" pid="$2"
  for _t in $(seq 1 480); do
    curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && return 0
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "FAIL_H800_ENGINE_EXITED_EARLY_${pid}_WAITING_${p}" >&2
      tail -n 30 /run_out/*.log 2>/dev/null | tail -n 60 >&2 || true
      return 1
    fi
    sleep 2
  done
  echo "FAIL_H800_ENGINE_TIMEOUT_${p}" >&2
  tail -n 30 /run_out/*.log 2>/dev/null | tail -n 60 >&2 || true
  return 1
}

PORTS=()
ENGINE_PIDS=()
if [ "$MODE" = "dp8" ]; then
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_CACHE_ROOT=/local_cache/vllm_dp8 \
  vllm serve /models/qwen4 --served-model-name "$SERVED_MODEL" --host 127.0.0.1 --port "$PORT" \
    -dp 8 -tp 1 --enable-expert-parallel $COMMON \
    --max-num-seqs "$DECODE_MAX_SEQS" --max-num-batched-tokens "$DECODE_MBT" $CG_FULL \
    > "/run_out/${RUN_ID}_server.log" 2>&1 &
  ENGINE_PIDS+=("$!"); PORTS+=("$PORT")
elif [ "$MODE" = "standalone_1die" ]; then
  CUDA_VISIBLE_DEVICES=0 VLLM_CACHE_ROOT=/local_cache/vllm_s1 \
  vllm serve /models/qwen4 --served-model-name "$SERVED_MODEL" --host 127.0.0.1 --port "$PORT" -tp 1 \
    $COMMON --max-num-seqs "$DECODE_MAX_SEQS" --max-num-batched-tokens "$PREFILL_MBT" $CG_FULL \
    > "/run_out/${RUN_ID}_s1.log" 2>&1 &
  ENGINE_PIDS+=("$!"); PORTS+=("$PORT")
else
  P_COUNT=5; SWING_START=3; SWING_DEF=3
  [ "$MODE" = "pd_6p2d" ] && P_COUNT=6
  [ "$MODE" = "pd_4p4d" ] && P_COUNT=4
  [ "$MODE" = "pd_2p2d" ] && { P_COUNT=2; SWING_START=1; SWING_DEF=2; }
  SWING_N="${SWING_COUNT:-$SWING_DEF}"
  for ((i=0; i<EXPECTED_GPUS; i++)); do
    p=$((BASE_PORT + i))
    nixl_p=$((NIXL_SIDE_CHANNEL_BASE_PORT + i))
    is_swing=0
    if [ "${AUTO_REBIND:-0}" = "1" ] && [ "$i" -ge "$SWING_START" ] && [ "$i" -lt $((SWING_START + SWING_N)) ]; then
      is_swing=1
    fi
    if [ "$i" -lt "$P_COUNT" ]; then
      eid="p${i}"; mbt="$PREFILL_MBT"; mns="$PREFILL_MAX_SEQS"
      role="kv_producer"; [ "$KV_ROLE_MODE" = "kv_both" ] || [ "$is_swing" -eq 1 ] && role="kv_both"
      if [ "$UNIFIED_CUDAGRAPH" = "1" ] || [ "$is_swing" -eq 1 ]; then extra="$CG_FULL"; else extra="--enforce-eager"; fi
    else
      eid="d$((i - P_COUNT))"; mbt="$DECODE_MBT"; mns="$DECODE_MAX_SEQS"
      role="kv_consumer"; [ "$KV_ROLE_MODE" = "kv_both" ] || [ "$is_swing" -eq 1 ] && role="kv_both"
      extra="$CG_FULL"
    fi
    [ "$is_swing" -eq 1 ] && eid="b$((i - SWING_START))"
    KV="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"${role}\"}"
    CUDA_VISIBLE_DEVICES="${i}" VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT="${nixl_p}" \
    VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
    vllm serve /models/qwen4 --served-model-name "$SERVED_MODEL" --host 127.0.0.1 --port "$p" -tp 1 \
      $COMMON --max-num-seqs "$mns" --max-num-batched-tokens "$mbt" $extra \
      --kv-transfer-config "$KV" > "/run_out/${RUN_ID}_${eid}.log" 2>&1 &
    ep="$!"; ENGINE_PIDS+=("$ep"); PORTS+=("$p")
    if [ "$STAGGER_BOOT_MODE" = "serial" ] || { [ "$STAGGER_BOOT_MODE" = "first" ] && [ "$i" -eq 0 ]; }; then
      wait_one_port "$p" "$ep"
    fi
  done
fi
for idx in "${!PORTS[@]}"; do
  wait_one_port "${PORTS[$idx]}" "${ENGINE_PIDS[$idx]}"
done
echo "READY_H800_${RUN_ID}"
'

RESET_URLS="http://127.0.0.1:${PORT}"
P_COUNT=5; SWING_START=3; SWING_DEF=3; MIN_P_DEF=4; MIN_D_DEF=2
[ "$MODE" = "pd_6p2d" ] && P_COUNT=6
[ "$MODE" = "pd_4p4d" ] && P_COUNT=4
[ "$MODE" = "pd_2p2d" ] && { P_COUNT=2; SWING_START=1; SWING_DEF=2; MIN_P_DEF=1; MIN_D_DEF=1; }

if [ "$IS_PD_MODE" -eq 1 ]; then
  RESET_URLS="$(python3 -c "b=int('$BASE_PORT'); n=int('$EXPECTED_GPUS'); print(','.join(f'http://127.0.0.1:{b+i}' for i in range(n)))")"
  RP="$(python3 -c "b=int('$BASE_PORT'); p=int('$P_COUNT'); print(','.join(f'127.0.0.1:{b+i}' for i in range(p)))")"
  RD="$(python3 -c "b=int('$BASE_PORT'); p=int('$P_COUNT'); n=int('$EXPECTED_GPUS'); print(','.join(f'127.0.0.1:{b+i}' for i in range(p, n)))")"
  if [ "$RS_MODE" = "rust_stock" ]; then
    RUST_FLAGS=(--routing-policy least_tokens --link-backoff-secs 15)
  else
    RUST_FLAGS=(--routing-policy p_balanced --min-prefix-hash-bytes 512
      --auto-fanout-concentration "${AUTO_FANOUT_CONC:-0.40}" --auto-fanout-disarm "${AUTO_FANOUT_DISARM:-0.25}"
      --prefill-affinity-max-slack "${PREFILL_AFFINITY_MAX_SLACK:-4}" --prefill-backup-depth 2
      --enable-dual-ledger-prefix --enable-adaptive-prefill-cost --link-backoff-secs 15)
    if [ "${AUTO_REBIND:-0}" = "1" ]; then
      SWING_N="${SWING_COUNT:-$SWING_DEF}"
      SWING="$(python3 -c "b=int('$BASE_PORT'); off=int('$SWING_START'); n=int('$SWING_N'); print(','.join(f'127.0.0.1:{b+off+i}' for i in range(n)))")"
      RUST_FLAGS+=(--decode-tpot-slo-ms "${DECODE_TPOT_SLO_MS:-25.0}"
        --auto-rebind-enabled --auto-rebind-swing-endpoints "$SWING"
        --auto-rebind-min-p "${AUTO_REBIND_MIN_P:-$MIN_P_DEF}" --auto-rebind-min-d "${AUTO_REBIND_MIN_D:-$MIN_D_DEF}"
        --auto-rebind-interval-ms 500 --auto-rebind-sustain-ticks "${AUTO_REBIND_SUSTAIN_TICKS:-8}"
        --auto-rebind-cooldown-secs "${AUTO_REBIND_COOLDOWN:-8}"
        --auto-rebind-p-overload-tokens 5000 --auto-rebind-d-overload-reqs "${AUTO_REBIND_D_REQS:-36}")
    fi
    [ "${AUTO_SJF_PRIORITY:-0}" = "1" ] && RUST_FLAGS+=(--auto-sjf-priority)
    if [ "${LONG_REQUEST_TOKEN_THRESHOLD:-0}" != "0" ]; then
      RUST_FLAGS+=(--long-request-token-threshold "${LONG_REQUEST_TOKEN_THRESHOLD}"
        --long-request-p-slots "${LONG_REQUEST_P_SLOTS:-1}"
        --long-request-max-inflight "${LONG_REQUEST_MAX_INFLIGHT:-0}")
    fi
    if [ "${ADMISSION_BULK_MAX_P_TOKENS:-0}" != "0" ] || [ "${ADMISSION_BULK_MAX_D_REQS:-0}" != "0" ] || [ "${ADMISSION_BULK_MAX_TPOT_MS:-0}" != "0" ]; then
      RUST_FLAGS+=(--admission-bulk-max-p-tokens "${ADMISSION_BULK_MAX_P_TOKENS:-0}"
        --admission-bulk-max-d-reqs "${ADMISSION_BULK_MAX_D_REQS:-0}"
        --admission-bulk-max-tpot-ms "${ADMISSION_BULK_MAX_TPOT_MS:-0}")
    fi
  fi
  "$RS_BIN" --host 127.0.0.1 --port "$PORT" --prefillers "$RP" --decoders "$RD" \
    "${RUST_FLAGS[@]}" --max-model-len "$MAX_MODEL_LEN" --max-body-mb 64 --no-timing-log \
    > "$OUT_DIR/${RUN_ID}_rs.log" 2>&1 &
  RS_PID=$!
  RS_OK=0
  for _i in $(seq 1 40); do
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { RS_OK=1; break; }
    ! kill -0 "$RS_PID" 2>/dev/null && { echo "FAIL_H800_ROUTER_EXITED_EARLY" >&2; exit 1; }
    sleep 0.5
  done
  [ "$RS_OK" -eq 1 ] || { echo "FAIL_H800_ROUTER_TIMEOUT_${PORT}" >&2; exit 1; }
fi

H800_NUM_DIES="$EXPECTED_GPUS"
H800_HW_PROF="nvidia_h800_141g_${EXPECTED_GPUS}die"
if [ "$BENCH_MODE" = "cc_v2" ]; then
  if [ "${AUTO_SATURATION_PROBE:-0}" = "1" ] || [ "${AUTO_SATURATION_PROBE:-}" = "true" ] || [ "${AUTO_SATURATION_PROBE:-}" = "True" ]; then
    SP_OUT="$OUT_DIR/${RUN_ID}_saturation_envelope.json"
    SP_HW="nvidia_h800_141g_8die_5p3d"
    [ "$MODE" = "dp8" ] && SP_HW="nvidia_h800_141g_8die_dp8"
    [ "$MODE" = "pd_2p2d" ] && SP_HW="nvidia_h800_141g_4die_2p2d"
    python3 -m infer_rsi.bench.saturation_probe --hardware "$SP_HW" --model qwen4_35b_a3b \
      --workload cc_bench_v2_composite --probe-mode "${SATURATION_PROBE_MODE:-mixed}" \
      --url "http://127.0.0.1:${PORT}" --model-name "$SERVED_MODEL" --output-json "$SP_OUT"
    if [ -z "${CCV2_CONCURRENCY_PER_DIE:-}" ] || [ "${CCV2_CONCURRENCY_PER_DIE}" = "0" ]; then
      eval "$(python3 - "$SP_OUT" "$H800_NUM_DIES" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
nd = int(sys.argv[2])
pd = max(2, int(d.get("concurrency_per_die_recommended") or 8))
c = pd * nd
print(f"CCV2_CONCURRENCY_PER_DIE={pd}; CCV2_REQUESTS={max(64, c*2)}; CCV2_WARMUP={max(16, c//2)}")
PY
)"
    fi
  fi
  _EFF_CPD="${CCV2_CONCURRENCY_PER_DIE:-8}"
  if [ -n "${CCV2_CONCURRENCY:-}" ] && [ "${CCV2_CONCURRENCY}" -gt 0 ] 2>/dev/null; then
    _EFF_CONC="${CCV2_CONCURRENCY}"
  else
    _EFF_CONC=$(( _EFF_CPD * H800_NUM_DIES ))
  fi
  _DEF_REQS=$(( _EFF_CONC * 2 )); [ "$_DEF_REQS" -lt 64 ] && _DEF_REQS=64
  _DEF_WARM=$(( _EFF_CONC / 2 )); [ "$_DEF_WARM" -lt 16 ] && _DEF_WARM=16
  CCV2_ARGS=(--url "http://127.0.0.1:${PORT}" --model "$SERVED_MODEL" --stage-id "$RUN_ID"
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "$H800_HW_PROF" --num-dies "$H800_NUM_DIES"
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-$_DEF_REQS}" --concurrency "${CCV2_CONCURRENCY:-0}"
    --concurrency-per-die "${_EFF_CPD}"
    --rounds "${CCV2_ROUNDS:-3}" --warmup "${CCV2_WARMUP:-$_DEF_WARM}"
    --mm-warmup-per-prefill "${MM_WARMUP_PER_PREFILL}"
    --mm-payload-order "${MM_PAYLOAD_ORDER}"
    --power-source gpu --chip-tag "H800" --gpu-indices "$GPU_IDS"
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  if [ "$MODE" = "dp8" ]; then
    CCV2_ARGS+=(--mm-warmup-num-prefills 8)
  elif [ "$MODE" = "standalone_1die" ]; then
    CCV2_ARGS+=(--mm-warmup-num-prefills 1)
  else
    _MM_SN="${SWING_COUNT:-$SWING_DEF}"
    for ((_mi=0; _mi<EXPECTED_GPUS; _mi++)); do
      if [ "$_mi" -lt "$P_COUNT" ] || { [ "${AUTO_REBIND:-0}" = "1" ] && [ "$_mi" -ge "$SWING_START" ] && [ "$_mi" -lt $((SWING_START + _MM_SN)) ]; }; then
        CCV2_ARGS+=(--mm-warmup-target-url "http://127.0.0.1:$((BASE_PORT + _mi))")
      fi
    done
  fi
  IFS="," read -r -a _RU_ARR <<< "$RESET_URLS"
  for _ru in "${_RU_ARR[@]}"; do [ -n "$_ru" ] && CCV2_ARGS+=(--reset-url "$_ru"); done
  [ -n "${SUBSETS:-}" ] && CCV2_ARGS+=(--subsets "$SUBSETS")
  [ -n "${MOONCAKE_TRACE:-}" ] && [ -f "$MOONCAKE_TRACE" ] && CCV2_ARGS+=(--mooncake-trace "$MOONCAKE_TRACE")
  python3 -m infer_rsi.bench.cc_stage_score "${CCV2_ARGS[@]}"
elif [ "$BENCH_MODE" = "mme" ]; then
  MME_SCRIPT="${MME_EVAL_SCRIPT:?Set MME_EVAL_SCRIPT for bench_mode=mme}"
  MME_DATA="${MME_DATASET_DIR:?Set MME_DATASET_DIR for bench_mode=mme}"
  python3 "$MME_SCRIPT" --dataset-dir "$MME_DATA" --base-url "http://127.0.0.1:${PORT}" \
    --model "$SERVED_MODEL" --concurrency "${MME_CONCURRENCY:-32}" --enable-thinking false \
    --output-json "$OUT_DIR/${RUN_ID}_mme.json" --predictions-jsonl "$OUT_DIR/${RUN_ID}_mme_preds.jsonl"
else
  _GFS_NP="$EXPECTED_GPUS"; [ "$IS_PD_MODE" -eq 1 ] && _GFS_NP="$P_COUNT"
  python3 -m infer_rsi.bench.gpu_fair_sweep --rs-url "http://127.0.0.1:${PORT}" --arm "$RUN_ID" \
    --mm-warmup-per-prefill "${MM_WARMUP_PER_PREFILL}" --mm-warmup-num-prefills "$_GFS_NP" \
    --gpu-indices "$GPU_IDS" --run-id "$RUN_ID" --git-sha "$GIT_SHA" --hw-profile "$H800_HW_PROF" \
    --image-tag "$IMG" --topology "$TOPOLOGY" --params-json "$(cat "$SPEC_JSON")" \
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json"
fi
echo "DONE_H800_${RUN_ID}_OK $(date -Is)"
