#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner (`a5_cc_ladder`): Parameterized Atlas A5 CC-Bench v1.1 Runner.
# Driven strictly by an archived JSON Run-Spec (zero ad-hoc launch scripts).
set -euo pipefail
SPEC_JSON="${1:?Usage: a5_cc_ladder.sh <run_spec.json>}"
KIT="${KIT:-/mnt/sfs_turbo/kit_root}"
LAB_ROOT="${LAB_ROOT:-$KIT/open-infer-rsi-lab}"
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"
python3 -m infer_rsi.cli ops verify-spec "$SPEC_JSON" --script-id a5_cc_ladder --repo-root "$LAB_ROOT"

eval "$(python3 - "$SPEC_JSON" <<'PY'
import json, os, shlex, sys
s = json.load(open(sys.argv[1]))
for k in ("run_id","node_id","mode","img","va_tar","git_sha","port","base_port","sched_policy","rs_mode","rs_bin","sweeps","enable_slice_priority","poisson_qps","rebind_instance","rebind_port","rebind_from","rebind_to","cache_dir","out_dir","archive_dir","topology","use_opt","ec_cpu_bytes","bench_mode","stage_label","ccv2_requests","ccv2_concurrency","ccv2_concurrency_per_die","ccv2_rounds","ccv2_warmup","mooncake_trace","auto_saturation_probe","auto_rebind","auto_rebind_sustain_p2d","auto_rebind_cooldown_p2d","auto_rebind_idle_home_p","auto_rebind_idle_home_ticks","kv_cache_layout"):
    env_k = k.upper()
    raw = s.get(k, None)
    v = str(raw) if (raw is not None and str(raw) != "") else os.environ.get(env_k, "")
    print(f"{env_k}={shlex.quote(v)}")
PY
)"

DOCKER="${CONTAINER_CLI:-$(command -v docker || command -v nerdctl || echo docker)}"
CNAME="${CONTAINER_PREFIX:-ccbench-a5}-${NODE_ID}-${RUN_ID}"
HOST_IP="$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}' || hostname -I 2>/dev/null | awk '{print $1}' || echo 127.0.0.1)"
[ -n "$HOST_IP" ] || HOST_IP="127.0.0.1"
RS_PID=""
RUN_START_EPOCH="$(date +%s)"
cleanup() {
  [ -n "${RS_PID:-}" ] && kill -0 "$RS_PID" 2>/dev/null && { kill "$RS_PID" 2>/dev/null || true; sleep 0.5; kill -9 "$RS_PID" 2>/dev/null || true; }
  "$DOCKER" stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  "$DOCKER" rm -f "$CNAME" >/dev/null 2>&1 || true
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
trap '_rsi_rc=$?; _rsi_dt=$(( ($(date +%s) - _RSI_T0) * 1000 )); python3 -m infer_rsi.ops.tool_kb_profiler record --tool a5_cc_ladder --exit-code "$_rsi_rc" --duration-ms "$_rsi_dt" >/dev/null 2>&1 || true; cleanup' EXIT

for try in 1 2 3 4 5; do
  SMI_OUT="$(npu-smi info)"; busy=0
  for d in 0 1 2 3 4 5 6 7; do
    grep -Eq "No running processes found in NPU ${d}( |$)" <<< "$SMI_OUT" || busy=1
  done
  [ "$busy" -eq 0 ] && break
  [ "$try" -eq 5 ] && { echo "ABORT: #${NODE_ID} dies busy after 5 retries"; exit 1; }
  sleep 3
done
mkdir -p "$OUT_DIR" "$CACHE_DIR" "$ARCHIVE_DIR"
find "$CACHE_DIR" -name '*lock*' -delete 2>/dev/null || true
cp -f "$SPEC_JSON" "$OUT_DIR/${RUN_ID}_spec.json"
_SPEC_MM_WARM="$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1])).get("mm_warmup_per_prefill"); print("" if v is None else v)' "$SPEC_JSON")"
if [ -n "$_SPEC_MM_WARM" ]; then MM_WARMUP_PER_PREFILL="$_SPEC_MM_WARM"; else : "${MM_WARMUP_PER_PREFILL:=2}"; fi

if [ -n "${ENABLE_VIT_ACLGRAPH:-}" ] && [ -z "${CUDAGRAPH_MM_ENCODER:-}" ]; then
  CUDAGRAPH_MM_ENCODER="${ENABLE_VIT_ACLGRAPH}"
fi
if [ "${PRESET:-}" = "s36_champion" ]; then
  : "${KV_CACHE_LAYOUT:=BLHNC}"
  : "${PREFILL_MBT:=16384}"
  : "${DECODE_MBT:=8192}"
  : "${ENABLE_NPUGRAPH_EX:=false}"
  : "${HC_DECOMPOSED_PREFILL_MIN_ROWS:=2048}"
  : "${PREFILL_MTP_ATTN_ONLY:=1}"
  : "${CUDAGRAPH_MM_ENCODER:=1}"
  : "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:=1024,4096,8192}"
  : "${PREFILL_DECOUPLE_VIT_CG:=1}"
  : "${AUTO_REBIND:=1}"
  : "${AUTO_REBIND_D_REQS:=36}"
  : "${AUTO_REBIND_MIN_P:=4}"
  : "${AUTO_REBIND_MIN_D:=2}"
  : "${AUTO_REBIND_SUSTAIN_TICKS:=4}"
  : "${AUTO_REBIND_COOLDOWN:=4}"
  : "${SPECULATIVE_TOKENS:=1}"
  : "${DISABLE_MTP:=0}"
  : "${EC_CPU_BYTES:=0}"
  : "${QSA_META_TRITON:=1}"
elif [ -n "${PRESET:-}" ]; then
  echo "ABORT: unknown PRESET=${PRESET}" >&2
  exit 2
fi
EC_BYTES_EFF="${EC_CPU_BYTES:-0}"
VFIRST_FALSE_EFF="${VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-1}"
EFF_ENV_LINE="EFFECTIVE_ENV preset=${PRESET:-none} mode=${MODE} use_opt=${USE_OPT} kv_layout=${KV_CACHE_LAYOUT:-BLHNC} p_mbt=${PREFILL_MBT:-16384} d_mbt=${DECODE_MBT:-8192} ngex=${ENABLE_NPUGRAPH_EX:-true} hc_pmin=${HC_DECOMPOSED_PREFILL_MIN_ROWS:-default} vit_cg=${CUDAGRAPH_MM_ENCODER:-0} vit_b=${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-none} p_decouple=${PREFILL_DECOUPLE_VIT_CG:-0} ec_bytes=${EC_BYTES_EFF} auto_rebind=${AUTO_REBIND:-0} swing=${SWING_COUNT:-3} d_reqs=${AUTO_REBIND_D_REQS:-36} ft=${AUTO_REBIND_SUSTAIN_TICKS:-8}/${AUTO_REBIND_COOLDOWN:-10} ft_p2d=${AUTO_REBIND_SUSTAIN_P2D:-same}/${AUTO_REBIND_COOLDOWN_P2D:-same} idle_home=${AUTO_REBIND_IDLE_HOME_P:-off}/${AUTO_REBIND_IDLE_HOME_TICKS:-6} min_p=${AUTO_REBIND_MIN_P:-4} min_d=${AUTO_REBIND_MIN_D:-2} sjf=${AUTO_SJF_PRIORITY:-0} tpot_donor=${AUTO_REBIND_TPOT_DONOR_RATIO:-0} p_mtp_attn=${PREFILL_MTP_ATTN_ONLY:-0} qsa_meta=${QSA_META_TRITON:-0} vfirst_f=${VFIRST_FALSE_EFF} gdn_ckpt=${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0} spec_tok=${SPECULATIVE_TOKENS:-2} dis_mtp=${DISABLE_MTP:-0}"
echo "$EFF_ENV_LINE"
printf '%s\n' "$EFF_ENV_LINE" > "$OUT_DIR/${RUN_ID}_effective_env.txt"

EXTRA_VOLS=""
for p in /etc/ascend_driver.conf /etc/ascend_install.info /etc/ascend_mode /etc/ascend_ub_mode /etc/hccn.conf /usr/local/bin/npu-smi /usr/local/sbin/npu-smi; do
  [ -e "$p" ] && EXTRA_VOLS="$EXTRA_VOLS -v $p:$p:ro"
done
DEV_ARGS=()
for d in /dev/davinci0 /dev/davinci1 /dev/davinci2 /dev/davinci3 /dev/davinci4 /dev/davinci5 /dev/davinci6 /dev/davinci7 /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc /dev/svm0; do
  [ -e "$d" ] && DEV_ARGS+=(--device="$d")
done
"$DOCKER" stop -t 15 "$CNAME" >/dev/null 2>&1 || true; "$DOCKER" rm -f "$CNAME" >/dev/null 2>&1 || true
"$DOCKER" run -d --name "$CNAME" --net=host --ipc=host --privileged \
  "${DEV_ARGS[@]}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro $EXTRA_VOLS \
  -v /mnt/sfs_turbo/models:/models:ro -v "$KIT":/a5_kit -v "$CACHE_DIR":/local_cache \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

"$DOCKER" exec -e HOST_IP="$HOST_IP" -e KIT="$KIT" -e MODE="$MODE" -e USE_OPT="$USE_OPT" -e VA_TAR="$VA_TAR" \
  -e PORT="$PORT" -e BASE_PORT="$BASE_PORT" -e SCHED_POLICY="$SCHED_POLICY" -e OUT_DIR="$OUT_DIR" -e RUN_ID="$RUN_ID" -e EC_CPU_BYTES="$EC_CPU_BYTES" -e AUTO_REBIND="${AUTO_REBIND:-0}" -e SWING_COUNT="${SWING_COUNT:-3}" -e KV_CACHE_LAYOUT="${KV_CACHE_LAYOUT:-BLHNC}" -e QSA_META_TRITON="${QSA_META_TRITON:-0}" -e GDN_INTERNAL_PREFILL_CHECKPOINTS="${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0}" -e VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE="${VFIRST_FALSE_EFF}" -e SKIP_TEXTGR_NZ_PREFILL="${SKIP_TEXTGR_NZ_PREFILL:-0}" -e PREFILL_MTP_ATTN_ONLY="${PREFILL_MTP_ATTN_ONLY:-0}" -e MTP_W8A8_MOE="${MTP_W8A8_MOE:-0}" -e DISABLE_MTP="${DISABLE_MTP:-0}" -e SPECULATIVE_TOKENS="${SPECULATIVE_TOKENS:-2}" -e CUDAGRAPH_MM_ENCODER="${CUDAGRAPH_MM_ENCODER:-0}" -e ENCODER_CUDAGRAPH_TOKEN_BUDGETS="${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-}" -e PREFILL_DECOUPLE_VIT_CG="${PREFILL_DECOUPLE_VIT_CG:-0}" -e PREFILL_MBT="${PREFILL_MBT:-16384}" -e DECODE_MBT="${DECODE_MBT:-8192}" -e ENABLE_NPUGRAPH_EX="${ENABLE_NPUGRAPH_EX:-true}" -e HC_DECOMPOSED_PREFILL_MIN_ROWS="${HC_DECOMPOSED_PREFILL_MIN_ROWS:-}" \
  "$CNAME" bash -lc '
set -euo pipefail
export SOC_VERSION=ascend950dt_9582 OMP_NUM_THREADS=4 GBSA_PAGE_SIZE=128 ASCEND_ENABLE_USE_FABRIC_MEM=1 HCCL_BUFFSIZE=1024
export ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TASK_QUEUE_ENABLE=1 VLLM_HOST_IP="$HOST_IP" HCCL_IF_IP=127.0.0.1
[ -n "${KV_CACHE_LAYOUT:-}" ] && [ "${KV_CACHE_LAYOUT}" != "auto" ] && export VLLM_KV_CACHE_LAYOUT="$KV_CACHE_LAYOUT"
export TRITON_CACHE_DIR=/local_cache/triton TORCH_EXTENSIONS_DIR=/local_cache/torch_ext
if [ "$USE_OPT" = "1" ]; then
  tar -xzf "$VA_TAR" -C /vllm-workspace/vllm-ascend vllm_ascend
  export VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1 VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS=1024
  export VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1 VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE="${VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-1}" VLLM_ASCEND_MOONCAKE_KV_BOTH=1
  [ "${QSA_META_TRITON:-0}" = "1" ] && export VLLM_ASCEND_QSA_META_TRITON=1
  [ -n "${HC_DECOMPOSED_PREFILL_MIN_ROWS:-}" ] && export VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS="$HC_DECOMPOSED_PREFILL_MIN_ROWS"
  [ "${MTP_W8A8_MOE:-0}" = "1" ] && export VLLM_ASCEND_MTP_W8A8_MOE=1
  python3 - <<PYEOF
from vllm_ascend.models.qwen4_exp.opt_config import hc_decomposed_prefill_min_rows
print("[HW_PROFILE_VERIFY] prefill_min_rows=", hc_decomposed_prefill_min_rows(), flush=True)
PYEOF
fi
LOGD="/a5_kit/${OUT_DIR#${KIT:-/mnt/sfs_turbo/kit_root}/}"; mkdir -p "$LOGD"
POL=""; [ -n "$SCHED_POLICY" ] && POL="--scheduling-policy $SCHED_POLICY"
EC_BYTES_EFF="${EC_CPU_BYTES:-0}"
EC_ARG=""; [ -n "$EC_BYTES_EFF" ] && [ "$EC_BYTES_EFF" != "0" ] && EC_ARG="--ec-transfer-config {\"ec_connector\":\"ECCPUConnector\",\"ec_role\":\"ec_both\",\"ec_connector_extra_config\":{\"ec_cpu_bytes\":${EC_BYTES_EFF}}}"
SPEC_N="${SPECULATIVE_TOKENS:-2}"
SPEC_ARG=""
if [ "${DISABLE_MTP:-0}" != "1" ] && [ "${SPEC_N}" != "0" ]; then
  SPEC_ARG="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_N}}"
fi
COMMON="--trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":false,\"dp_shared_memory\":false} $SPEC_ARG $POL $EC_ARG"
if [ "$MODE" = "dp8" ]; then
  ENGINE_PIDS=()
  NGEX="${ENABLE_NPUGRAPH_EX:-true}"
  ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":${NGEX}}}"
  [ "$USE_OPT" = "1" ] && { export VLLM_ASCEND_MTP_W8A8_LM_HEAD=1; ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":${NGEX}},\"weight_nz_mode\":2}"; }
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_CACHE_ROOT=/local_cache/vllm \
  vllm serve /models/Qwen4-35B-A3B-w4a8-mxfp --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" \
    -dp 8 --enable-expert-parallel $COMMON --max-num-seqs 128 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 \
    --additional-config "$ADD" --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}" \
    > "$LOGD/${RUN_ID}_server.log" 2>&1 &
  PORTS=("$PORT")
else
  PORTS=()
  ENGINE_PIDS=()
  P_COUNT=5
  [ "$MODE" = "pd_6p2d" ] && P_COUNT=6
  [ "$MODE" = "pd_4p4d" ] && P_COUNT=4
  NGEX="${ENABLE_NPUGRAPH_EX:-true}"
  P_MBT="${PREFILL_MBT:-16384}"
  D_MBT="${DECODE_MBT:-8192}"
  for i in 0 1 2 3 4 5 6 7; do
    p=$((BASE_PORT+i)); PORTS+=("$p"); kp=$((BASE_PORT-1000+i*10))
    P_ONLY_ENV=""
    if [ "$USE_OPT" = "0" ]; then
      lmh=0; kvonly=0
      if [ "$i" -lt "$P_COUNT" ]; then role=kv_producer; eid="p${i}"; mns=64; mbt="$P_MBT"; extra="--enforce-eager --additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}}"
      else role=kv_consumer; eid="d$((i-P_COUNT))"; mns=128; mbt="$D_MBT"; extra="--additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":${NGEX}}} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}"; fi
    elif [ "${AUTO_REBIND:-0}" = "1" ] && [ "$i" -ge 3 ] && [ "$i" -lt $((3 + ${SWING_COUNT:-3})) ]; then
      mm_cg=""
      if [ "${CUDAGRAPH_MM_ENCODER:-0}" = "1" ]; then
        mm_cg=",\"cudagraph_mm_encoder\":true"
        if [ -n "${ENCODER_CUDAGRAPH_TOKEN_BUDGETS:-}" ]; then
          _eb="${ENCODER_CUDAGRAPH_TOKEN_BUDGETS// /}"; _eb="${_eb#[}"; _eb="${_eb%]}"
          [ -n "$_eb" ] && mm_cg="${mm_cg},\"encoder_cudagraph_token_budgets\":[${_eb}]"
        fi
      fi
      role=kv_both; eid="b$((i-3))"; lmh=1; kvonly=0; mns=128; mbt="$P_MBT"; extra="--additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":${NGEX}},\"weight_nz_mode\":2,\"multistream_overlap_shared_expert\":true} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]${mm_cg}}"
    elif [ "$i" -lt "$P_COUNT" ]; then
      # A5 applies gdn_internal_prefill_checkpoints only on pure kv_producer dies (never kv_both);
      # default stays 0 (A5 S41 showed -1.40 pts vs S42, inverse of A3 pure_p +1.14 pts).
      gdn_ckpt=""
      if [ "${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0}" = "1" ] || [ "${GDN_INTERNAL_PREFILL_CHECKPOINTS:-0}" = "pure_p" ]; then
        gdn_ckpt=",\"gdn_internal_prefill_checkpoints\":true"
      fi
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
      [ "${SKIP_TEXTGR_NZ_PREFILL:-0}" = "1" ] && P_ONLY_ENV="$P_ONLY_ENV VLLM_ASCEND_SKIP_TEXTGR_NZ=1"
      [ "${PREFILL_MTP_ATTN_ONLY:-0}" = "1" ] && P_ONLY_ENV="$P_ONLY_ENV VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1"
      role=kv_producer; eid="p${i}"; lmh=0; kvonly=1; mns=64; mbt="$P_MBT"; extra="${p_eager} --additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":false},\"weight_nz_mode\":2${gdn_ckpt}} ${mm_cg_p}"
    else
      role=kv_consumer; eid="d$((i-P_COUNT))"; lmh=1; kvonly=0; mns=128; mbt="$D_MBT"; extra="--additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":${NGEX}},\"weight_nz_mode\":2,\"multistream_overlap_shared_expert\":true} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}"
    fi
    KV="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"${role}\",\"kv_port\":${kp},\"engine_id\":\"${RUN_ID}_${eid}\",\"kv_connector_extra_config\":{\"transfer_backend\":\"memfabric\",\"memfabric_transfer_protocol\":\"device_urma\",\"prefill\":{\"dp_size\":1,\"tp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1}}}"
    env ${P_ONLY_ENV} ASCEND_RT_VISIBLE_DEVICES=${i} VLLM_ASCEND_MTP_W8A8_LM_HEAD=${lmh} VLLM_ASCEND_PREFILL_MTP_KV_ONLY=${kvonly} VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
    vllm serve /models/Qwen4-35B-A3B-w4a8-mxfp --served-model-name qwen4-35b-a3b --host 0.0.0.0 --port "$p" $COMMON \
      --max-num-seqs "$mns" --max-num-batched-tokens "$mbt" --gpu-memory-utilization 0.88 $extra --kv-transfer-config "$KV" > "$LOGD/${RUN_ID}_${eid}.log" 2>&1 &
    ENGINE_PIDS+=("$!")
  done
fi
for p in "${PORTS[@]}"; do
  ok=0; for t in $(seq 1 540); do
    curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && { ok=1; break; }
    for ep in "${ENGINE_PIDS[@]:-}"; do
      [ -n "$ep" ] && ! kill -0 "$ep" 2>/dev/null && { echo "FAIL_ENGINE_EXITED_EARLY_${ep}_WAITING_${p}"; tail -n 30 "$LOGD/"*.log | tail -n 60; exit 1; }
    done
    sleep 2
  done
  [ "$ok" -eq 1 ] || { echo "FAIL_ENGINE_${p}"; tail -n 30 "$LOGD/"*.log | tail -n 60; exit 1; }
done
echo "READY_${RUN_ID}_ALL_ENGINES"
'

RESET_URLS="http://127.0.0.1:${PORT}"
if [ "$MODE" = "pd_5p3d" ] || [ "$MODE" = "pd_6p2d" ] || [ "$MODE" = "pd_4p4d" ]; then
  RESET_URLS="$(python3 -c "b=int('$BASE_PORT'); print(','.join(f'http://127.0.0.1:{b+i}' for i in range(8)))")"
  if [ "$RS_MODE" = "rust_sr_bring" ] || [ "$RS_MODE" = "rust_stock" ]; then
    if [ "$MODE" = "pd_6p2d" ]; then
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3)),127.0.0.1:$((BASE_PORT+4)),127.0.0.1:$((BASE_PORT+5))"
      RD="127.0.0.1:$((BASE_PORT+6)),127.0.0.1:$((BASE_PORT+7))"
    elif [ "$MODE" = "pd_4p4d" ]; then
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3))"
      RD="127.0.0.1:$((BASE_PORT+4)),127.0.0.1:$((BASE_PORT+5)),127.0.0.1:$((BASE_PORT+6)),127.0.0.1:$((BASE_PORT+7))"
    else
      RP="127.0.0.1:$((BASE_PORT)),127.0.0.1:$((BASE_PORT+1)),127.0.0.1:$((BASE_PORT+2)),127.0.0.1:$((BASE_PORT+3)),127.0.0.1:$((BASE_PORT+4))"
      RD="127.0.0.1:$((BASE_PORT+5)),127.0.0.1:$((BASE_PORT+6)),127.0.0.1:$((BASE_PORT+7))"
    fi
    if [ "$RS_MODE" = "rust_stock" ]; then
      RUST_FLAGS=(--routing-policy least_tokens)
    else
      RUST_FLAGS=(--routing-policy p_balanced --min-prefix-hash-bytes 512
        --auto-fanout-concentration "${AUTO_FANOUT_CONC:-0.40}" --auto-fanout-disarm "${AUTO_FANOUT_DISARM:-0.25}"
        --prefill-affinity-max-slack "${PREFILL_AFFINITY_MAX_SLACK:-4}" --prefill-backup-depth 2
        --enable-dual-ledger-prefix --enable-adaptive-prefill-cost
        --link-backoff-secs 15)
      if [ "${AUTO_REBIND:-0}" = "1" ]; then
        SWING_N="${SWING_COUNT:-3}"
        SWING="$(python3 -c "b=int('$BASE_PORT'); n=int('$SWING_N'); print(','.join(f'127.0.0.1:{b+3+i}' for i in range(n)))")"
        RUST_FLAGS+=(--decode-tpot-slo-ms 25.0
          --auto-rebind-enabled --auto-rebind-swing-endpoints "$SWING"
          --auto-rebind-min-p "${AUTO_REBIND_MIN_P:-4}" --auto-rebind-min-d "${AUTO_REBIND_MIN_D:-2}" --auto-rebind-interval-ms 500
          --auto-rebind-sustain-ticks "${AUTO_REBIND_SUSTAIN_TICKS:-8}" --auto-rebind-cooldown-secs "${AUTO_REBIND_COOLDOWN:-10}"
          --auto-rebind-drain-cooldown-mult "${AUTO_REBIND_DRAIN_COOLDOWN_MULT:-0}"
          --auto-rebind-tpot-donor-ratio "${AUTO_REBIND_TPOT_DONOR_RATIO:-0}"
          --auto-rebind-p-overload-tokens 5000 --auto-rebind-d-overload-reqs "${AUTO_REBIND_D_REQS:-36}")
        [ -n "${AUTO_REBIND_SUSTAIN_P2D:-}" ] && RUST_FLAGS+=(--auto-rebind-sustain-ticks-p2d "${AUTO_REBIND_SUSTAIN_P2D}")
        [ -n "${AUTO_REBIND_COOLDOWN_P2D:-}" ] && RUST_FLAGS+=(--auto-rebind-cooldown-secs-p2d "${AUTO_REBIND_COOLDOWN_P2D}")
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
    RS_ROOT="/tmp/rs_${NODE_ID}_${RUN_ID}"; rm -rf "$RS_ROOT"; mkdir -p "$RS_ROOT/config/pipelines" "$RS_ROOT/logs"
    cp -a "$KIT/etc/rs_deploy/pipelines/." "$RS_ROOT/config/pipelines/"
    cp "$KIT/etc/rs_deploy/anthropic_error_type_config.yaml" "$KIT/etc/rs_deploy/metrics_config_vllm_0.11.0.yaml" "$RS_ROOT/config/"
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
    "$KIT/bin/rs-config-tool" -name "rs_${RUN_ID}" -template "$KIT/etc/rs_deploy/route-server-template.yaml" -target "$RS_ROOT" \
      -host 127.0.0.1 -port "$PORT" -infer-mode PD -infer-module-version pipeline -static-infos "max_num_seqs#128,api_server_count#1" \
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
      --model qwen4-35b-a3b --base-concurrency "${ELASTICITY_BASE_C:-64}" \
      --surge-multiplier "${ELASTICITY_SURGE_MULT:-2.0}" \
      --ttft-sla-ms "${ELASTICITY_TTFT_SLA:-1500}" --tpot-sla-ms "${ELASTICITY_TPOT_SLA:-25}" \
      --out "$OUT_DIR/${RUN_ID}_${sc}.json" || true
  done
elif [ "${BENCH_MODE:-}" = "cc_v2" ]; then
  if [ "${AUTO_SATURATION_PROBE:-0}" = "1" ] || [ "${AUTO_SATURATION_PROBE:-}" = "true" ] || [ "${AUTO_SATURATION_PROBE:-}" = "True" ]; then
    SP_OUT="$OUT_DIR/${RUN_ID}_saturation_envelope.json"
    SP_HW="atlas_a5_950dt_8die_5p3d"; [ "$MODE" = "dp8" ] && SP_HW="atlas_a5_950dt_8die_dp8"
    python3 -m infer_rsi.bench.saturation_probe --hardware "$SP_HW" --model qwen4_35b_a3b \
      --workload cc_bench_v2_composite --probe-mode "${SATURATION_PROBE_MODE:-mixed}" \
      --url "http://127.0.0.1:${PORT}" --model-name qwen4-35b-a3b \
      --output-json "$SP_OUT"
    if [ -z "${CCV2_CONCURRENCY_PER_DIE:-}" ] || [ "${CCV2_CONCURRENCY_PER_DIE}" = "0" ]; then
      eval "$(python3 - "$SP_OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
pd = max(2, int(d.get("concurrency_per_die_recommended") or 12))
c = pd * 8
print(f"CCV2_CONCURRENCY_PER_DIE={pd}; CCV2_REQUESTS={max(64, c*2)}; CCV2_WARMUP={max(16, c//2)}")
PY
)"
    fi
  fi
  echo "MM_WARMUP_ENV mm_warmup_per_prefill=${MM_WARMUP_PER_PREFILL}"
  printf 'MM_WARMUP_ENV mm_warmup_per_prefill=%s\n' "${MM_WARMUP_PER_PREFILL}" >> "$OUT_DIR/${RUN_ID}_effective_env.txt"
  CCV2_ARGS=(--url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b --stage-id "$RUN_ID"
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "atlas_a5_950dt_8die" --num-dies 8
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-48}" --concurrency "${CCV2_CONCURRENCY:-0}"
    --concurrency-per-die "${CCV2_CONCURRENCY_PER_DIE:-4}"
    --rounds "${CCV2_ROUNDS:-3}" --warmup "${CCV2_WARMUP:-24}"
    --mm-warmup-per-prefill "${MM_WARMUP_PER_PREFILL}"
    --power-source npu --chip-tag "Ascend950DT"
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  if [ "$MODE" = "dp8" ]; then
    CCV2_ARGS+=(--mm-warmup-num-prefills 8)
  else
    _MM_PC=5; [ "$MODE" = "pd_6p2d" ] && _MM_PC=6; [ "$MODE" = "pd_4p4d" ] && _MM_PC=4
    _MM_SN="${SWING_COUNT:-3}"
    for _mi in 0 1 2 3 4 5 6 7; do
      if [ "$_mi" -lt "$_MM_PC" ] || { [ "$USE_OPT" = "1" ] && [ "${AUTO_REBIND:-0}" = "1" ] && [ "$_mi" -ge 3 ] && [ "$_mi" -lt $((3 + _MM_SN)) ]; }; then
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
    --output-dir "$OUT_DIR" --output-json "$OUT_DIR/${RUN_ID}_mme.json" \
    --predictions-jsonl "$OUT_DIR/${RUN_ID}_mme_preds.jsonl"
else
  EXTRA_SWEEP=()
  [ "$ENABLE_SLICE_PRIORITY" = "True" ] || [ "$ENABLE_SLICE_PRIORITY" = "true" ] || [ "$ENABLE_SLICE_PRIORITY" = "1" ] && EXTRA_SWEEP+=(--enable-slice-priority)
  [ -n "$POISSON_QPS" ] && [ "$POISSON_QPS" != "0" ] && EXTRA_SWEEP+=(--poisson-qps "$POISSON_QPS" --rebind-admin-url "http://127.0.0.1:${PORT}" --rebind-instance "$REBIND_INSTANCE" --rebind-port "$REBIND_PORT" --rebind-from-role "$REBIND_FROM" --rebind-to-role "$REBIND_TO")
  python3 -m infer_rsi.bench.cc_fair_sweep --url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b \
    --tag "$RUN_ID" --hw-profile "atlas_a5_950dt_8die" --image-tag "$IMG" --git-sha "$GIT_SHA" \
    --topology "$TOPOLOGY" --chip-tag "Ascend950DT" --sweeps "$SWEEPS" --reset-urls "$RESET_URLS" \
    --params-json "$(cat "$SPEC_JSON")" --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json" "${EXTRA_SWEEP[@]}"
fi
echo "DONE_${RUN_ID}_OK $(date -Is)"
