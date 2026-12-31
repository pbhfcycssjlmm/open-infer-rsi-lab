#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner (`a3_cc_ladder`): Parameterized Atlas A3 (910C) 8-Die CC-Bench v1.1 Runner.
# Driven strictly by an archived JSON Run-Spec (zero ad-hoc launch scripts).
set -euo pipefail
SPEC_JSON="${1:?Usage: a3_cc_ladder.sh <run_spec.json>}"
LAB_ROOT="${LAB_ROOT:-/root/lab_root/open-infer-rsi-lab}"
RS_KIT="${RS_KIT:-/root/lab_root/rs_kit}"
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"
python3 -m infer_rsi.cli ops verify-spec "$SPEC_JSON" --script-id a3_cc_ladder --repo-root "$LAB_ROOT"

eval "$(python3 - "$SPEC_JSON" <<'PY'
import json, os, shlex, sys
s = json.load(open(sys.argv[1]))
for k in ("run_id","mode","img","va_tar","git_sha","devs","npu_ids","port","base_port","sched_policy","rs_mode","rs_bin","sweeps","enable_slice_priority","cache_dir","out_dir","archive_dir","topology","use_opt","model_dir","bench_mode","stage_label","ccv2_requests","ccv2_concurrency","ccv2_concurrency_per_die","ccv2_rounds","ccv2_warmup","mm_warmup_per_prefill","mooncake_trace","auto_saturation_probe","auto_rebind","auto_rebind_idle_home_p","auto_rebind_idle_home_ticks","rebind_instance","rebind_port","rebind_from","rebind_to"):
    env_k = k.upper()
    raw = s.get(k, None)
    v = str(raw) if (raw is not None and str(raw) != "") else os.environ.get(env_k, "")
    print(f"{env_k}={shlex.quote(v)}")
PY
)"

CNAME="ccbench-a3-${RUN_ID}"
RS_PID=""
RUN_START_EPOCH="$(date +%s)"
cleanup() {
  [ -n "${RS_PID:-}" ] && kill -0 "$RS_PID" 2>/dev/null && { kill "$RS_PID" 2>/dev/null || true; sleep 0.5; kill -9 "$RS_PID" 2>/dev/null || true; }
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
  python3 - "$RUN_START_EPOCH" <<'PYCLEAN' 2>/dev/null || true
import glob, os, sys
t0 = int(sys.argv[1]) - 5
in_use = set()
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
}
_RSI_T0="$(date +%s)"
trap '_rsi_rc=$?; _rsi_dt=$(( ($(date +%s) - _RSI_T0) * 1000 )); python3 -m infer_rsi.ops.tool_kb_profiler record --tool a3_cc_ladder --exit-code "$_rsi_rc" --duration-ms "$_rsi_dt" >/dev/null 2>&1 || true; cleanup' EXIT

for try in 1 2 3 4 5; do
  SMI_OUT="$(npu-smi info)"; busy=0
  for nid in ${NPU_IDS//,/ }; do
    grep -Eq "No running processes found in NPU ${nid}( |$)" <<< "$SMI_OUT" || busy=1
  done
  [ "$busy" -eq 0 ] && break
  [ "$try" -eq 5 ] && { echo "ABORT: A3 NPUs ${NPU_IDS} busy"; exit 1; }
  sleep 3
done
mkdir -p "$OUT_DIR" "$CACHE_DIR" "$ARCHIVE_DIR"
cp -f "$SPEC_JSON" "$OUT_DIR/${RUN_ID}_spec.json"

if [ "${PRESET:-}" = "s49a_champion" ]; then
  : "${KV_CACHE_LAYOUT:=auto}"
  : "${PREFILL_MBT:=8192}"
  : "${DECODE_MBT:=8192}"
  : "${DECODE_MAX_SEQS:=128}"
  : "${ENGRAM_CPU_OFFLOAD:=true}"
  : "${HC_DECOMPOSED_PERSISTENT:=1}"
  : "${HC_DECOMPOSED_MAX_ROWS:=1024}"
  : "${HC_DECOMPOSED_PREFILL_MIN_ROWS:=2048}"
  : "${CUDAGRAPH_MM_ENCODER:=1}"
  : "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:=1024,4096,8192}"
  : "${PREFILL_DECOUPLE_VIT_CG:=1}"
  : "${AUTO_SJF_PRIORITY:=1}"
  : "${AUTO_REBIND_TPOT_DONOR_RATIO:=0.55}"
  : "${SPECULATIVE_TOKENS:=2}"
  : "${DISABLE_MTP:=0}"
elif [ "${PRESET:-}" = "s53a_champion" ] || [ "${PRESET:-}" = "s54a_champion" ] || [ "${PRESET:-}" = "s57_champion" ] || [ "${PRESET:-}" = "s61_champion" ]; then
  : "${KV_CACHE_LAYOUT:=auto}"
  if [ "${PRESET}" = "s61_champion" ]; then
    : "${PREFILL_MBT:=6400}"
    : "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:=256,512,1024,4096,8192}"
  else
    : "${PREFILL_MBT:=8192}"
    : "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:=1024,4096,8192}"
  fi
  : "${DECODE_MBT:=8192}"
  : "${DECODE_MAX_SEQS:=128}"
  : "${ENGRAM_CPU_OFFLOAD:=true}"
  : "${HC_DECOMPOSED_PERSISTENT:=1}"
  : "${HC_DECOMPOSED_MAX_ROWS:=1024}"
  : "${HC_DECOMPOSED_PREFILL_MIN_ROWS:=auto}"
  : "${CUDAGRAPH_MM_ENCODER:=1}"
  : "${PREFILL_DECOUPLE_VIT_CG:=1}"
  : "${AUTO_SJF_PRIORITY:=1}"
  : "${AUTO_REBIND_TPOT_DONOR_RATIO:=0.55}"
  : "${PREFILL_MTP_ATTN_ONLY:=1}"
  : "${SPECULATIVE_TOKENS:=1}"
  : "${DISABLE_MTP:=0}"
  : "${VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:=0}"
  if [ "${PRESET}" = "s57_champion" ] || [ "${PRESET}" = "s61_champion" ]; then
    : "${SWING_COUNT:=2}"
    : "${GDN_INTERNAL_PREFILL_CHECKPOINTS:=pure_p}"
  elif [ "${PRESET}" = "s54a_champion" ]; then
    : "${GDN_INTERNAL_PREFILL_CHECKPOINTS:=pure_p}"
  else
    : "${GDN_INTERNAL_PREFILL_CHECKPOINTS:=0}"
  fi
elif [ -n "${PRESET:-}" ]; then
  echo "ABORT: unknown PRESET=${PRESET}" >&2
  exit 2
fi
: "${MM_WARMUP_PER_PREFILL:=2}"
EFF_ENV_LINE="EFFECTIVE_ENV preset=${PRESET:-none} kv_layout=${KV_CACHE_LAYOUT:-BLHNC} p_mbt=${PREFILL_MBT:-auto} d_mbt=${DECODE_MBT:-auto} d_mns=${DECODE_MAX_SEQS:-auto} engram_off=${ENGRAM_CPU_OFFLOAD:-true} ec_bytes=${EC_CPU_BYTES:-auto} swing=${SWING_COUNT:-auto} min_p=${AUTO_REBIND_MIN_P:-auto} min_d=${AUTO_REBIND_MIN_D:-auto} idle_hp=${AUTO_REBIND_IDLE_HOME_P:-off} idle_ht=${AUTO_REBIND_IDLE_HOME_TICKS:-6} hc_persist=${HC_DECOMPOSED_PERSISTENT:-0} hc_max_r=${HC_DECOMPOSED_MAX_ROWS:-default} hc_pmin=${HC_DECOMPOSED_PREFILL_MIN_ROWS:-default} vit_cg=${CUDAGRAPH_MM_ENCODER:-0} vit_b=${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-none} p_decouple=${PREFILL_DECOUPLE_VIT_CG:-0} sjf=${AUTO_SJF_PRIORITY:-0} tpot_donor=${AUTO_REBIND_TPOT_DONOR_RATIO:-0} p_mtp_attn=${PREFILL_MTP_ATTN_ONLY:-0} vfirst_f=${VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-0} gdn_ckpt=${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0} moe_qreuse=${VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE:-0} spec_tok=${SPECULATIVE_TOKENS:-${MTP_TOKENS:-2}} dis_mtp=${DISABLE_MTP:-0} mm_warm=${MM_WARMUP_PER_PREFILL}"
echo "$EFF_ENV_LINE"
printf '%s\n' "$EFF_ENV_LINE" > "$OUT_DIR/${RUN_ID}_effective_env.txt"

DEV_ARGS=()
for d in ${DEVS//,/ }; do DEV_ARGS+=(--device "/dev/davinci${d}"); done
EXTRA_VOLS=""
for p in /etc/ascend_install.info /etc/hccn.conf /usr/local/sbin/npu-smi /usr/local/bin/npu-smi; do
  [ -e "$p" ] && EXTRA_VOLS="$EXTRA_VOLS -v $p:$p:ro"
done
VA_MOUNT=()
VA_BASE=""
if [ -n "${VA_TAR:-}" ] && [ -f "$VA_TAR" ]; then
  VA_MOUNT=(-v "$(dirname "$VA_TAR")":/va_stage:ro)
  VA_BASE="/va_stage/$(basename "$VA_TAR")"
fi
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true; docker rm -f "$CNAME" >/dev/null 2>&1 || true
docker run -d --name "$CNAME" --net=host --ipc=host --privileged --shm-size=64g \
  "${DEV_ARGS[@]}" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro $EXTRA_VOLS \
  -v "$MODEL_DIR":/models/qwen4:ro -v "$OUT_DIR":/run_out -v "$CACHE_DIR":/local_cache \
  -v "$LAB_ROOT":/lab_root:ro "${VA_MOUNT[@]}" \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

docker exec -e MODE="$MODE" -e USE_OPT="$USE_OPT" -e VA_TAR="$VA_BASE" \
  -e DEVS="$DEVS" -e PORT="$PORT" -e BASE_PORT="$BASE_PORT" -e SCHED_POLICY="$SCHED_POLICY" -e RUN_ID="$RUN_ID" \
  -e AUTO_REBIND="${AUTO_REBIND:-0}" -e SWING_COUNT="${SWING_COUNT:-}" -e STANDBY_SLEEP_MODE="${STANDBY_SLEEP_MODE:-0}" \
  -e EC_CPU_BYTES="${EC_CPU_BYTES:-}" -e ENGRAM_CPU_OFFLOAD="${ENGRAM_CPU_OFFLOAD:-}" \
  -e PREFILL_MBT="${PREFILL_MBT:-}" -e DECODE_MBT="${DECODE_MBT:-}" -e DECODE_MAX_SEQS="${DECODE_MAX_SEQS:-}" \
  -e TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}" -e KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}" \
  -e WEIGHT_NZ_MODE="${WEIGHT_NZ_MODE:-}" -e MTP_W8A8_MOE="${MTP_W8A8_MOE:-0}" \
  -e HC_DECOMPOSED_PERSISTENT="${HC_DECOMPOSED_PERSISTENT:-0}" -e HC_DECOMPOSED_PREFILL_MIN_ROWS="${HC_DECOMPOSED_PREFILL_MIN_ROWS:-}" -e HC_DECOMPOSED_MAX_ROWS="${HC_DECOMPOSED_MAX_ROWS:-}" \
  -e CUDAGRAPH_MM_ENCODER="${CUDAGRAPH_MM_ENCODER:-0}" -e ENCODER_CUDAGRAPH_TOKEN_BUDGETS="${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-}" -e PREFILL_DECOUPLE_VIT_CG="${PREFILL_DECOUPLE_VIT_CG:-0}" -e KV_CACHE_LAYOUT="${KV_CACHE_LAYOUT:-BLHNC}" \
  -e PREFILL_MTP_ATTN_ONLY="${PREFILL_MTP_ATTN_ONLY:-0}" -e SKIP_TEXTGR_NZ_PREFILL="${SKIP_TEXTGR_NZ_PREFILL:-0}" -e GDN_INTERNAL_PREFILL_CHECKPOINTS="${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0}" \
  -e VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE="${VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-0}" \
  -e VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE="${VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE:-0}" \
  -e GDN_PREFILL_FUSED_QKV_NORM="${GDN_PREFILL_FUSED_QKV_NORM:-0}" \
  -e MULTISTREAM_OVERLAP="${MULTISTREAM_OVERLAP:-0}" -e SPECULATIVE_TOKENS="${SPECULATIVE_TOKENS:-${MTP_TOKENS:-2}}" -e MTP_TOKENS="${SPECULATIVE_TOKENS:-${MTP_TOKENS:-2}}" -e DISABLE_MTP="${DISABLE_MTP:-0}" -e ENABLE_PROFILER="${ENABLE_PROFILER:-0}" "$CNAME" bash -lc '
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export OMP_NUM_THREADS=4 GBSA_PAGE_SIZE=128 ASCEND_ENABLE_USE_FABRIC_MEM=1 HCCL_BUFFSIZE=1024 HCCL_IF_IP=127.0.0.1
if [ "${TASK_QUEUE_ENABLE:-1}" = "0" ]; then export TASK_QUEUE_ENABLE=0; else export TASK_QUEUE_ENABLE=1; fi
export ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072
if [ "${KV_CACHE_LAYOUT:-BLHNC}" != "auto" ]; then export VLLM_KV_CACHE_LAYOUT="${KV_CACHE_LAYOUT:-BLHNC}"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_CACHE_DIR=/local_cache/triton VLLM_CACHE_ROOT=/local_cache/vllm
if [ "$USE_OPT" = "1" ]; then
  tar -xzf "$VA_TAR" -C /vllm-workspace/vllm-ascend vllm_ascend
  export VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE=1
  export VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE="${VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-0}"
  export VLLM_ASCEND_QSA_META_TRITON=1 VLLM_ASCEND_MTP_W8A8_LM_HEAD=1 VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1 VLLM_ASCEND_MOONCAKE_KV_BOTH=1
  [ "${MTP_W8A8_MOE:-0}" = "1" ] && export VLLM_ASCEND_MTP_W8A8_MOE=1
  [ "${HC_DECOMPOSED_PERSISTENT:-0}" = "1" ] && export VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1
  [ -n "${HC_DECOMPOSED_PREFILL_MIN_ROWS:-}" ] && export VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS="$HC_DECOMPOSED_PREFILL_MIN_ROWS"
  [ -n "${HC_DECOMPOSED_MAX_ROWS:-}" ] && export VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS="$HC_DECOMPOSED_MAX_ROWS"
  [ "${GDN_PREFILL_FUSED_QKV_NORM:-0}" = "1" ] && export VLLM_ASCEND_GDN_PREFILL_FUSED_QKV_NORM=1
  [ "${VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE:-0}" = "1" ] && export VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE=1
fi
POL=""; [ -n "$SCHED_POLICY" ] && POL="--scheduling-policy $SCHED_POLICY"
EC_BYTES_EFF="${EC_CPU_BYTES:-}"; [ -z "$EC_BYTES_EFF" ] && [ "$USE_OPT" = "1" ] && EC_BYTES_EFF="2147483648"
EC_ARG=""; [ -n "$EC_BYTES_EFF" ] && [ "$EC_BYTES_EFF" != "0" ] && EC_ARG="--ec-transfer-config {\"ec_connector\":\"ECCPUConnector\",\"ec_role\":\"ec_both\",\"ec_connector_extra_config\":{\"ec_cpu_bytes\":${EC_BYTES_EFF}}}"
ENGRAM_OFF="${ENGRAM_CPU_OFFLOAD:-true}"
P_MBT="${PREFILL_MBT:-}"; [ -z "$P_MBT" ] && { [ "$USE_OPT" = "1" ] && P_MBT="16384" || P_MBT="8192"; }
D_MBT="${DECODE_MBT:-}"; [ -z "$D_MBT" ] && { [ "$USE_OPT" = "1" ] && D_MBT="8192" || D_MBT="4096"; }
D_MNS="${DECODE_MAX_SEQS:-}"; [ -z "$D_MNS" ] && { [ "$USE_OPT" = "1" ] && D_MNS="128" || D_MNS="64"; }
NZ_JSON=""; [ -n "${WEIGHT_NZ_MODE:-}" ] && NZ_JSON=",\"weight_nz_mode\":${WEIGHT_NZ_MODE}"
GDN_CKPT_P_JSON=""; GDN_CKPT_B_JSON=""
case "${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0}" in
  1) GDN_CKPT_P_JSON=",\"gdn_internal_prefill_checkpoints\":true"; GDN_CKPT_B_JSON="$GDN_CKPT_P_JSON" ;;
  pure_p) GDN_CKPT_P_JSON=",\"gdn_internal_prefill_checkpoints\":true" ;;
esac
ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}${NZ_JSON}${GDN_CKPT_P_JSON}}"
ADD_B="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}${NZ_JSON}${GDN_CKPT_B_JSON}}"
ADD_D="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}${NZ_JSON}}"
[ "${MULTISTREAM_OVERLAP:-0}" = "1" ] && ADD_D="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}${NZ_JSON},\"multistream_overlap_shared_expert\":true}"
[ "${MULTISTREAM_OVERLAP:-0}" = "1" ] && ADD_B="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}${NZ_JSON}${GDN_CKPT_B_JSON},\"multistream_overlap_shared_expert\":true}"
if [ "$MODE" = "dp8" ]; then
  ENGINE_PIDS=()
  COMMON="--trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":false,\"dp_shared_memory\":false} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":2} $POL"
  ASCEND_RT_VISIBLE_DEVICES="$DEVS" \
  vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" \
    -dp 8 --enable-expert-parallel $COMMON --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.88 \
    --additional-config "$ADD" --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64]}" \
    > "/run_out/${RUN_ID}_server.log" 2>&1 &
  ENGINE_PIDS+=("$!")
  PORTS=("$PORT")
elif [ "$MODE" = "standalone_1die" ]; then
  ENGINE_PIDS=()
  SPEC_N="${SPECULATIVE_TOKENS:-${MTP_TOKENS:-2}}"
  MTP_ARG=""; [ "${DISABLE_MTP:-0}" != "1" ] && [ "${SPEC_N}" != "0" ] && MTP_ARG="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_N}}"
  PROF_ARG=""
  if [ "${ENABLE_PROFILER:-0}" = "1" ]; then
    mkdir -p /run_out/prof
    export VLLM_TORCH_PROFILER_DIR=/run_out/prof
    PROF_ARG="--profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"/run_out/prof\",\"torch_profiler_with_stack\":false,\"torch_profiler_with_flops\":false,\"torch_profiler_use_gzip\":false}"
  fi
  ASCEND_RT_VISIBLE_DEVICES="$DEVS" VLLM_CACHE_ROOT="/local_cache/vllm_s1" \
  vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" -tp 1 \
    --trust-remote-code --quantization ascend --dtype bfloat16 --max-model-len 32768 \
    --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 \
    --engram-config "{\"cpu_offload\":${ENGRAM_OFF},\"dp_shared_memory\":false}" $MTP_ARG $POL $EC_ARG $PROF_ARG \
    --max-num-seqs "$D_MNS" --max-num-batched-tokens "$P_MBT" --gpu-memory-utilization 0.90 --additional-config "$ADD_D" \
    --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64,96,128]}" \
    > "/run_out/${RUN_ID}_s1.log" 2>&1 &
  ENGINE_PIDS+=("$!")
  PORTS=("$PORT")
else
  IFS="," read -r -a DEV_ARR <<< "$DEVS"
  SPEC_N="${SPECULATIVE_TOKENS:-${MTP_TOKENS:-2}}"
  MTP_ARG=""; [ "${DISABLE_MTP:-0}" != "1" ] && [ "${SPEC_N}" != "0" ] && MTP_ARG="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_N}}"
  KVD_ARG=""; [ -n "${KV_CACHE_DTYPE:-}" ] && KVD_ARG="--kv-cache-dtype ${KV_CACHE_DTYPE}"
  COMMON_BASE="--trust-remote-code --quantization ascend --dtype bfloat16 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":${ENGRAM_OFF},\"dp_shared_memory\":false} $MTP_ARG $KVD_ARG $POL $EC_ARG"
  PORTS=()
  ENGINE_PIDS=()
  if [ "$MODE" = "pd_2tp2p_4d" ] || [ "$MODE" = "pd_3tp2p_2d" ]; then
    NP_INST=2; [ "$MODE" = "pd_3tp2p_2d" ] && NP_INST=3
    ND_INST=$((8 - NP_INST * 2))
    idx=0
    for ((pi=0; pi<NP_INST; pi++)); do
      p=$((BASE_PORT+idx)); PORTS+=("$p"); kp=$((BASE_PORT+10000+idx*20))
      dev="${DEV_ARR[$((pi*2))]},${DEV_ARR[$((pi*2+1))]}"
      eid="p${pi}"
      KV="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_producer\",\"kv_port\":${kp},\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":2,\"pp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"kv_lease_duration\":120}}"
      env ASCEND_RT_VISIBLE_DEVICES="${dev}" VLLM_ASCEND_PREFILL_MTP_KV_ONLY="1" VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
      vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$p" -tp 2 $COMMON_BASE \
        --max-num-seqs 64 --max-num-batched-tokens "$P_MBT" --gpu-memory-utilization 0.90 --enforce-eager --additional-config "$ADD" --kv-transfer-config "$KV" > "/run_out/${RUN_ID}_${eid}.log" 2>&1 &
      idx=$((idx+1))
    done
    for ((di=0; di<ND_INST; di++)); do
      p=$((BASE_PORT+idx)); PORTS+=("$p"); kp=$((BASE_PORT+10000+idx*20))
      dev="${DEV_ARR[$((NP_INST*2+di))]}"
      eid="d${di}"
      KV="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_consumer\",\"kv_port\":${kp},\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":2,\"pp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"kv_lease_duration\":120}}"
      env ASCEND_RT_VISIBLE_DEVICES="${dev}" VLLM_ASCEND_PREFILL_MTP_KV_ONLY="0" VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
      vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$p" -tp 1 $COMMON_BASE \
        --max-num-seqs "$D_MNS" --max-num-batched-tokens "$D_MBT" --gpu-memory-utilization 0.90 --additional-config "$ADD_D" \
        --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64,96,128]}" \
        --kv-transfer-config "$KV" > "/run_out/${RUN_ID}_${eid}.log" 2>&1 &
      idx=$((idx+1))
    done
  else
  COMMON="-tp 1 $COMMON_BASE"
  N_DIES="${#DEV_ARR[@]}"
  P_COUNT=5
  SWING_START=3
  [ "$MODE" = "pd_6p2d" ] && P_COUNT=6
  [ "$MODE" = "pd_4p4d" ] && P_COUNT=4
  [ "$MODE" = "pd_12p4d_16die" ] && { P_COUNT=12; SWING_START=6; }
  [ "$MODE" = "pd_10p6d_16die" ] && { P_COUNT=10; SWING_START=6; }
  [ "$MODE" = "pd_13p3d_16die" ] && { P_COUNT=13; SWING_START=7; }
  [ "$MODE" = "pd_14p2d_16die" ] && { P_COUNT=14; SWING_START=8; }
  SWING_DEF=3; [ "$N_DIES" -ge 16 ] && SWING_DEF=6
  SWING_N_EFF="${SWING_COUNT:-$SWING_DEF}"
  for ((i=0; i<N_DIES; i++)); do
    p=$((BASE_PORT+i)); PORTS+=("$p"); kp=$((BASE_PORT+10000+i*10)); dev="${DEV_ARR[$i]}"; kvonly=0; mns="$D_MNS"
    if [ "$USE_OPT" = "0" ]; then
      if [ "$i" -lt "$P_COUNT" ]; then role=kv_producer; eid="p${i}"; mbt=8192; mns=64; extra="--enforce-eager --additional-config $ADD"
      else role=kv_consumer; eid="d$((i-P_COUNT))"; mbt=4096; mns=64; extra="--additional-config $ADD_D --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64]}"; fi
    elif [ "${AUTO_REBIND:-0}" = "1" ] && [ "$i" -ge "$SWING_START" ] && [ "$i" -lt $((SWING_START + SWING_N_EFF)) ]; then
      mm_cg=""
      if [ "${CUDAGRAPH_MM_ENCODER:-0}" = "1" ]; then
        mm_cg=",\"cudagraph_mm_encoder\":true"
        if [ -n "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-}" ]; then
          _eb="${ENCODER_CUDAGRAPH_TOKEN_BUDGETS// /}"; _eb="${_eb#[}"; _eb="${_eb%]}"
          [ -n "$_eb" ] && mm_cg="${mm_cg},\"encoder_cudagraph_token_budgets\":[${_eb}]"
        fi
      fi
      role=kv_both; eid="b$((i-SWING_START))"; kvonly=0; mbt="$P_MBT"; extra="--additional-config $ADD_B --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64,96,128]${mm_cg}}"
    else
      if [ "$i" -lt "$P_COUNT" ]; then
        p_eager="--enforce-eager"
        mm_cg_p=""
        if [ "${CUDAGRAPH_MM_ENCODER:-0}" = "1" ]; then
          _eb_kv=""
          if [ -n "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-}" ]; then
            _eb="${ENCODER_CUDAGRAPH_TOKEN_BUDGETS// /}"; _eb="${_eb#[}"; _eb="${_eb%]}"
            [ -n "$_eb" ] && _eb_kv=",\"encoder_cudagraph_token_budgets\":[${_eb}]"
          fi
          if [ "${PREFILL_DECOUPLE_VIT_CG:-0}" = "1" ]; then
            p_eager=""
            mm_cg_p="--kernel-config {\"enable_jit_warmup\":false} --compilation-config {\"mode\":0,\"cudagraph_mode\":\"NONE\",\"cudagraph_mm_encoder\":true${_eb_kv}}"
          else
            mm_cg_p="--compilation-config {\"cudagraph_mm_encoder\":true${_eb_kv}}"
          fi
        fi
        role=kv_producer; eid="p${i}"; kvonly=1; mbt="$P_MBT"; mns=64; extra="${p_eager} --additional-config $ADD ${mm_cg_p}"
      else role=kv_consumer; eid="d$((i-P_COUNT))"; mbt="$D_MBT"; extra="--additional-config $ADD_D --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64,96,128]}"; fi
    fi
    SLEEP_ENV=""; SLEEP_FLAG=""; ADD_ENG="$ADD"
    if [ "${STANDBY_SLEEP_MODE:-0}" = "1" ] && { [ "$i" -eq 4 ] || [ "$i" -eq 7 ]; }; then
      SLEEP_ENV="VLLM_SERVER_DEV_MODE=1"; SLEEP_FLAG="--enable-sleep-mode"
      ADD_ENG="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false},\"weight_nz_mode\":0}"
      extra="${extra/--additional-config $ADD_B/--additional-config $ADD_ENG}"
      extra="${extra/--additional-config $ADD_D/--additional-config $ADD_ENG}"
      extra="${extra/--additional-config $ADD/--additional-config $ADD_ENG}"
    fi
    P_ONLY_ENV=""
    if [ "$role" = "kv_producer" ]; then
      [ "${PREFILL_MTP_ATTN_ONLY:-0}" = "1" ] && P_ONLY_ENV="$P_ONLY_ENV VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1"
      [ "${SKIP_TEXTGR_NZ_PREFILL:-0}" = "1" ] && P_ONLY_ENV="$P_ONLY_ENV VLLM_ASCEND_SKIP_TEXTGR_NZ=1"
    fi
    KV_LEASE="${KV_LEASE_DURATION:-120}"
    [ "$N_DIES" -ge 16 ] && [ -z "${KV_LEASE_DURATION:-}" ] && KV_LEASE=180
    KV="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"${role}\",\"kv_port\":${kp},\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"kv_lease_duration\":${KV_LEASE}}}"
    env ${SLEEP_ENV} ${P_ONLY_ENV} ASCEND_RT_VISIBLE_DEVICES="${dev}" VLLM_ASCEND_PREFILL_MTP_KV_ONLY="${kvonly}" VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
    vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$p" $COMMON $SLEEP_FLAG \
      --max-num-seqs "$mns" --max-num-batched-tokens "$mbt" --gpu-memory-utilization 0.90 $extra --kv-transfer-config "$KV" > "/run_out/${RUN_ID}_${eid}.log" 2>&1 &
    ENGINE_PIDS+=("$!")
  done
  fi
fi
for p in "${PORTS[@]}"; do
  ok=0; for t in $(seq 1 480); do
    curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && { ok=1; break; }
    for ep in "${ENGINE_PIDS[@]:-}"; do
      [ -n "$ep" ] && ! kill -0 "$ep" 2>/dev/null && { echo "FAIL_A3_ENGINE_EXITED_EARLY_${ep}_WAITING_${p}"; tail -n 30 "/run_out/"*.log | tail -n 60; exit 1; }
    done
    sleep 2
  done
  [ "$ok" -eq 1 ] || { echo "FAIL_A3_ENGINE_${p}"; tail -n 30 "/run_out/"*.log | tail -n 60; exit 1; }
done
echo "READY_A3_${RUN_ID}"
'

RESET_URLS="http://127.0.0.1:${PORT}"
if [ "$MODE" = "pd_5p3d" ] || [ "$MODE" = "pd_6p2d" ] || [ "$MODE" = "pd_4p4d" ] || [ "$MODE" = "pd_12p4d_16die" ] || [ "$MODE" = "pd_10p6d_16die" ] || [ "$MODE" = "pd_13p3d_16die" ] || [ "$MODE" = "pd_14p2d_16die" ] || [ "$MODE" = "pd_2tp2p_4d" ] || [ "$MODE" = "pd_3tp2p_2d" ]; then
  N_ENG=8; [ "$MODE" = "pd_2tp2p_4d" ] && N_ENG=6; [ "$MODE" = "pd_3tp2p_2d" ] && N_ENG=5
  case "$MODE" in pd_*_16die) N_ENG=16 ;; esac
  RESET_URLS="$(python3 -c "b=int('$BASE_PORT'); n=int('$N_ENG'); print(','.join(f'http://127.0.0.1:{b+i}' for i in range(n)))")"
  if [ "$RS_MODE" = "rust_sr_bring" ] || [ "$RS_MODE" = "rust_stock" ]; then
    if [ "$MODE" = "pd_2tp2p_4d" ]; then
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1))"
      RD="127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3)),127.0.0.1:$((BASE_PORT+4)),127.0.0.1:$((BASE_PORT+5))"
    elif [ "$MODE" = "pd_3tp2p_2d" ]; then
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2))"
      RD="127.0.0.1:$((BASE_PORT+3)),127.0.0.1:$((BASE_PORT+4))"
    elif [ "$MODE" = "pd_12p4d_16die" ] || [ "$MODE" = "pd_10p6d_16die" ] || [ "$MODE" = "pd_13p3d_16die" ] || [ "$MODE" = "pd_14p2d_16die" ]; then
      P_N=12
      [ "$MODE" = "pd_10p6d_16die" ] && P_N=10
      [ "$MODE" = "pd_13p3d_16die" ] && P_N=13
      [ "$MODE" = "pd_14p2d_16die" ] && P_N=14
      RP="$(python3 -c "b=int('$BASE_PORT'); p=int('$P_N'); print(','.join(f'127.0.0.1:{b+i}' for i in range(p)))")"
      RD="$(python3 -c "b=int('$BASE_PORT'); p=int('$P_N'); print(','.join(f'127.0.0.1:{b+i}' for i in range(p, 16)))")"
    elif [ "$MODE" = "pd_6p2d" ]; then
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3)),127.0.0.1:$((BASE_PORT+4)),127.0.0.1:$((BASE_PORT+5))"
      RD="127.0.0.1:$((BASE_PORT+6)),127.0.0.1:$((BASE_PORT+7))"
    elif [ "$MODE" = "pd_4p4d" ]; then
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3))"
      RD="127.0.0.1:$((BASE_PORT+4)),127.0.0.1:$((BASE_PORT+5)),127.0.0.1:$((BASE_PORT+6)),127.0.0.1:$((BASE_PORT+7))"
    else
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3)),127.0.0.1:$((BASE_PORT+4))"
      RD="127.0.0.1:$((BASE_PORT+5)),127.0.0.1:$((BASE_PORT+6)),127.0.0.1:$((BASE_PORT+7))"
    fi
    STANDBY_ARGS=()
    if [ "${STANDBY_SLEEP_MODE:-0}" = "1" ] && [ "$MODE" = "pd_5p3d" ]; then
      echo "=== STANDBY_SLEEP_INIT p4=$((BASE_PORT+4)) d1=$((BASE_PORT+7)) $(date -Is) ==="
      curl -sf -X POST "http://127.0.0.1:$((BASE_PORT+4))/sleep?level=1" >/dev/null
      curl -sf -X POST "http://127.0.0.1:$((BASE_PORT+7))/sleep?level=1" >/dev/null
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3))"
      RD="127.0.0.1:$((BASE_PORT+5)),127.0.0.1:$((BASE_PORT+6))"
      STANDBY_ARGS=(--standby-endpoints "prefill=127.0.0.1:$((BASE_PORT+4)),decode=127.0.0.1:$((BASE_PORT+7))"
        --scaleout-trigger-p-tokens "${SCALEOUT_TRIGGER_P_TOKENS:-4000}"
        --scaleout-trigger-d-reqs "${SCALEOUT_TRIGGER_D_REQS:-10}"
        --scaleout-trigger-tpot-ms "${SCALEOUT_TRIGGER_TPOT_MS:-24.0}")
    fi
    if [ "$RS_MODE" = "rust_stock" ]; then
      RUST_FLAGS=(--routing-policy least_tokens --link-backoff-secs 15)
    else
      RUST_FLAGS=(--routing-policy p_balanced --min-prefix-hash-bytes 512
        --auto-fanout-concentration "${AUTO_FANOUT_CONC:-0.40}" --auto-fanout-disarm "${AUTO_FANOUT_DISARM:-0.25}"
        --prefill-affinity-max-slack "${PREFILL_AFFINITY_MAX_SLACK:-4}" --prefill-backup-depth 2
        --enable-dual-ledger-prefix --enable-adaptive-prefill-cost
        --link-backoff-secs 15)
      if [ "${AUTO_REBIND:-0}" = "1" ]; then
        SWING_OFF=3; SWING_DEF=3; MIN_P_DEF=4; MIN_D_DEF=2
        if [ "$MODE" = "pd_12p4d_16die" ] || [ "$MODE" = "pd_10p6d_16die" ]; then
          SWING_OFF=6; SWING_DEF=6; MIN_P_DEF=8; MIN_D_DEF=4
        elif [ "$MODE" = "pd_13p3d_16die" ]; then
          SWING_OFF=7; SWING_DEF=6; MIN_P_DEF=7; MIN_D_DEF=3
        elif [ "$MODE" = "pd_14p2d_16die" ]; then
          SWING_OFF=8; SWING_DEF=6; MIN_P_DEF=8; MIN_D_DEF=2
        fi
        SWING_N="${SWING_COUNT:-$SWING_DEF}"
        SWING="$(python3 -c "b=int('$BASE_PORT'); off=int('$SWING_OFF'); n=int('$SWING_N'); print(','.join(f'127.0.0.1:{b+off+i}' for i in range(n)))")"
        RUST_FLAGS+=(--decode-tpot-slo-ms "${AUTO_REBIND_TPOT_SLO:-35.0}"
          --auto-rebind-enabled --auto-rebind-swing-endpoints "$SWING"
          --auto-rebind-min-p "${AUTO_REBIND_MIN_P:-$MIN_P_DEF}" --auto-rebind-min-d "${AUTO_REBIND_MIN_D:-$MIN_D_DEF}" --auto-rebind-interval-ms 500
          --auto-rebind-sustain-ticks "${AUTO_REBIND_SUSTAIN_TICKS:-8}" --auto-rebind-cooldown-secs "${AUTO_REBIND_COOLDOWN:-10}"
          --auto-rebind-drain-cooldown-mult "${AUTO_REBIND_DRAIN_COOLDOWN_MULT:-0}"
          --auto-rebind-tpot-donor-ratio "${AUTO_REBIND_TPOT_DONOR_RATIO:-0}"
          --auto-rebind-p-overload-tokens 5000 --auto-rebind-d-overload-reqs "${AUTO_REBIND_D_REQS:-32}")
        [ -n "${AUTO_REBIND_IDLE_HOME_P:-}" ] && RUST_FLAGS+=(--auto-rebind-idle-home-p "${AUTO_REBIND_IDLE_HOME_P}")
        [ -n "${AUTO_REBIND_IDLE_HOME_TICKS:-}" ] && RUST_FLAGS+=(--auto-rebind-idle-home-ticks "${AUTO_REBIND_IDLE_HOME_TICKS}")
      fi
      if [ "${AUTO_SJF_PRIORITY:-0}" = "1" ]; then
        RUST_FLAGS+=(--auto-sjf-priority)
      fi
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
      "${RUST_FLAGS[@]}" --max-model-len 32768 --max-body-mb 64 --no-timing-log > "$OUT_DIR/${RUN_ID}_rs.log" 2>&1 &
    RS_PID=$!
    for i in $(seq 1 40); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break; sleep 0.5; done
    sleep 2
  else
    RS_ROOT="/tmp/rs_a3_${RUN_ID}"; rm -rf "$RS_ROOT"; mkdir -p "$RS_ROOT/config/pipelines" "$RS_ROOT/logs"
    cp -a "$RS_KIT/etc/rs_deploy/pipelines/." "$RS_ROOT/config/pipelines/"
    cp "$RS_KIT/etc/rs_deploy/anthropic_error_type_config.yaml" "$RS_KIT/etc/rs_deploy/metrics_config_vllm_0.11.0.yaml" "$RS_ROOT/config/"
    if [ "$MODE" = "pd_6p2d" ]; then
      P_LIST="p0#127.0.0.1:$((BASE_PORT)),p1#127.0.0.1:$((BASE_PORT+1)),p2#127.0.0.1:$((BASE_PORT+2)),b0#127.0.0.1:$((BASE_PORT+3)),b1#127.0.0.1:$((BASE_PORT+4)),b2#127.0.0.1:$((BASE_PORT+5))"
      D_LIST="d0#127.0.0.1:$((BASE_PORT+6)),d1#127.0.0.1:$((BASE_PORT+7))"
    elif [ "$MODE" = "pd_4p4d" ]; then
      P_LIST="p0#127.0.0.1:$((BASE_PORT)),p1#127.0.0.1:$((BASE_PORT+1)),p2#127.0.0.1:$((BASE_PORT+2)),b0#127.0.0.1:$((BASE_PORT+3))"
      D_LIST="b1#127.0.0.1:$((BASE_PORT+4)),b2#127.0.0.1:$((BASE_PORT+5)),d0#127.0.0.1:$((BASE_PORT+6)),d1#127.0.0.1:$((BASE_PORT+7))"
    else
      P_LIST="p0#127.0.0.1:$((BASE_PORT)),p1#127.0.0.1:$((BASE_PORT+1)),p2#127.0.0.1:$((BASE_PORT+2)),b0#127.0.0.1:$((BASE_PORT+3)),b1#127.0.0.1:$((BASE_PORT+4))"
      D_LIST="b2#127.0.0.1:$((BASE_PORT+5)),d0#127.0.0.1:$((BASE_PORT+6)),d1#127.0.0.1:$((BASE_PORT+7))"
    fi
    "$RS_KIT/bin/rs-config-tool" -name "rs_${RUN_ID}" -template "$RS_KIT/etc/rs_deploy/route-server-template.yaml" -target "$RS_ROOT" \
      -host 127.0.0.1 -port "$PORT" -infer-mode PD -infer-module-version pipeline -static-infos "max_num_seqs#64,api_server_count#1" \
      -prefills "$P_LIST" -decodes "$D_LIST" -log-file-path "$RS_ROOT/logs/route-server.log" >/dev/null
    python3 -m infer_rsi.ops.rs_config_patch "$RS_ROOT" "$RS_MODE"
    ENV_ROUTE_SERVER_CONFIG_PATH="$RS_ROOT/config" ENV_ROUTE_SERVER_LOG_PATH="$RS_ROOT/logs" "$RS_BIN" > "$OUT_DIR/${RUN_ID}_rs.log" 2>&1 &
    RS_PID=$!
    for i in $(seq 1 40); do curl -sf "http://127.0.0.1:${PORT}/cluster/tidal-rebind/status" >/dev/null 2>&1 && break; sleep 0.5; done
    sleep 4
  fi
fi

if [ "${BENCH_MODE:-}" = "elasticity" ]; then
  for sc in ${ELASTICITY_SCENARIOS:-fast_jitter_anti_thrash overload_qos_shedding}; do
    echo "=== ELASTICITY_START ${sc} $(date -Is) ==="
    python3 -m infer_rsi.bench.elasticity_bench --scenario "$sc" --url "http://127.0.0.1:${PORT}" \
      --model qwen4-35b-a3b --base-concurrency "${ELASTICITY_BASE_C:-32}" \
      --surge-multiplier "${ELASTICITY_SURGE_MULT:-2.0}" \
      --ttft-sla-ms "${ELASTICITY_TTFT_SLA:-1500}" --tpot-sla-ms "${ELASTICITY_TPOT_SLA:-35}" \
      "${STANDBY_ARGS[@]}" \
      --out "$OUT_DIR/${RUN_ID}_${sc}.json" || true
  done
elif [ "${BENCH_MODE:-}" = "cc_v2" ]; then
  if [ "${AUTO_SATURATION_PROBE:-0}" = "1" ] || [ "${AUTO_SATURATION_PROBE:-}" = "true" ] || [ "${AUTO_SATURATION_PROBE:-}" = "True" ]; then
    SP_OUT="$OUT_DIR/${RUN_ID}_saturation_envelope.json"
    SP_HW="atlas_a3_910c_8die_5p3d"; [ "$MODE" = "dp8" ] && SP_HW="atlas_a3_910c_8die_dp8"
    python3 -m infer_rsi.bench.saturation_probe --hardware "$SP_HW" --model qwen4_35b_a3b \
      --workload cc_bench_v2_composite --probe-mode "${SATURATION_PROBE_MODE:-mixed}" \
      --url "http://127.0.0.1:${PORT}" --model-name qwen4-35b-a3b \
      --output-json "$SP_OUT"
    if [ -z "${CCV2_CONCURRENCY_PER_DIE:-}" ] || [ "${CCV2_CONCURRENCY_PER_DIE}" = "0" ]; then
      eval "$(python3 - "$SP_OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
pd = max(2, int(d.get("concurrency_per_die_recommended") or 6))
c = pd * 8
print(f"CCV2_CONCURRENCY_PER_DIE={pd}; CCV2_REQUESTS={max(64, c*2)}; CCV2_WARMUP={max(16, c//2)}")
PY
)"
    fi
  fi
  A3_NUM_DIES=8; A3_HW_PROF="atlas_a3_910c_8die"
  case "$MODE" in pd_*_16die) A3_NUM_DIES=16; A3_HW_PROF="atlas_a3_910c_16die" ;; esac
  CCV2_ARGS=(--url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b --stage-id "$RUN_ID"
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "$A3_HW_PROF" --num-dies "$A3_NUM_DIES"
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-48}" --concurrency "${CCV2_CONCURRENCY:-0}"
    --concurrency-per-die "${CCV2_CONCURRENCY_PER_DIE:-4}"
    --rounds "${CCV2_ROUNDS:-3}" --warmup "${CCV2_WARMUP:-24}"
    --mm-warmup-per-prefill "${MM_WARMUP_PER_PREFILL}"
    --power-source npu --chip-tag "Ascend910" --npu-ids "$NPU_IDS"
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  if [ "$MODE" = "dp8" ]; then
    CCV2_ARGS+=(--mm-warmup-num-prefills 8)
  elif [ "$MODE" = "standalone_1die" ]; then
    CCV2_ARGS+=(--mm-warmup-num-prefills 1)
  elif [ "$MODE" = "pd_2tp2p_4d" ] || [ "$MODE" = "pd_3tp2p_2d" ]; then
    _MM_NP=2; [ "$MODE" = "pd_3tp2p_2d" ] && _MM_NP=3
    for ((_mi=0; _mi<_MM_NP; _mi++)); do CCV2_ARGS+=(--mm-warmup-target-url "http://127.0.0.1:$((BASE_PORT+_mi))"); done
  else
    _MM_N=8; _MM_PC=5; _MM_SS=3; _MM_SDEF=3
    [ "$MODE" = "pd_6p2d" ] && _MM_PC=6
    [ "$MODE" = "pd_4p4d" ] && _MM_PC=4
    [ "$MODE" = "pd_12p4d_16die" ] && { _MM_N=16; _MM_PC=12; _MM_SS=6; _MM_SDEF=6; }
    [ "$MODE" = "pd_10p6d_16die" ] && { _MM_N=16; _MM_PC=10; _MM_SS=6; _MM_SDEF=6; }
    [ "$MODE" = "pd_13p3d_16die" ] && { _MM_N=16; _MM_PC=13; _MM_SS=7; _MM_SDEF=6; }
    [ "$MODE" = "pd_14p2d_16die" ] && { _MM_N=16; _MM_PC=14; _MM_SS=8; _MM_SDEF=6; }
    _MM_SN="${SWING_COUNT:-$_MM_SDEF}"
    for ((_mi=0; _mi<_MM_N; _mi++)); do
      if [ "${STANDBY_SLEEP_MODE:-0}" = "1" ] && [ "$MODE" = "pd_5p3d" ] && [ "$_mi" -eq 4 ]; then continue; fi
      if [ "$_mi" -lt "$_MM_PC" ] || { [ "$USE_OPT" = "1" ] && [ "${AUTO_REBIND:-0}" = "1" ] && [ "$_mi" -ge "$_MM_SS" ] && [ "$_mi" -lt $((_MM_SS + _MM_SN)) ]; }; then
        CCV2_ARGS+=(--mm-warmup-target-url "http://127.0.0.1:$((BASE_PORT+_mi))")
      fi
    done
  fi
  IFS="," read -r -a _RU_ARR <<< "$RESET_URLS"
  for _ru in "${_RU_ARR[@]}"; do [ -n "$_ru" ] && CCV2_ARGS+=(--reset-url "$_ru"); done
  [ -n "${MOONCAKE_TRACE:-}" ] && [ -f "$MOONCAKE_TRACE" ] && CCV2_ARGS+=(--mooncake-trace "$MOONCAKE_TRACE")
  python3 -m infer_rsi.bench.cc_stage_score "${CCV2_ARGS[@]}"
elif [ "${BENCH_MODE:-}" = "mme" ]; then
  MME_SCRIPT="${MME_EVAL_SCRIPT:?Set MME_EVAL_SCRIPT for bench_mode=mme}"
  MME_DATA="${MME_DATASET_DIR:?Set MME_DATASET_DIR for bench_mode=mme}"
  python3 "$MME_SCRIPT" --dataset-dir "$MME_DATA" --base-url "http://127.0.0.1:${PORT}" \
    --model qwen4-35b-a3b --concurrency "${MME_CONCURRENCY:-32}" --enable-thinking false \
    --output-json "$OUT_DIR/${RUN_ID}_mme.json" --predictions-jsonl "$OUT_DIR/${RUN_ID}_mme_preds.jsonl"
elif [ "${BENCH_MODE:-}" = "profile" ]; then
  python3 -m infer_rsi.bench.reprofile_4regime --url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b \
    --regimes "${PROFILE_REGIMES:-r1_c1_decode_4k,r2_c32_decode_2k,r4_c4_prefill_16k}" \
    --ctrl-prof-dir "$OUT_DIR/prof" --output-json "$OUT_DIR/${RUN_ID}_profile.json"
else
  EXTRA_SWEEP=()
  [ "$ENABLE_SLICE_PRIORITY" = "True" ] || [ "$ENABLE_SLICE_PRIORITY" = "true" ] || [ "$ENABLE_SLICE_PRIORITY" = "1" ] && EXTRA_SWEEP+=(--enable-slice-priority)
  python3 -m infer_rsi.bench.cc_fair_sweep --url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b \
    --tag "$RUN_ID" --hw-profile "atlas_a3_910c_8die" --image-tag "$IMG" --git-sha "$GIT_SHA" \
    --topology "$TOPOLOGY" --chip-tag "Ascend910" --npu-ids "$NPU_IDS" --sweeps "$SWEEPS" \
    --reset-urls "$RESET_URLS" --params-json "$(cat "$SPEC_JSON")" \
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json" "${EXTRA_SWEEP[@]}"
fi
echo "DONE_A3_${RUN_ID}_OK $(date -Is)"
