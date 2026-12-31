#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner (`a5_dsv41_cc_ladder`): Parameterized Atlas A5 (950DT) DeepSeek-V4.1-Flash Runner.
# Supports single-node DP8/EP8 colocated (`dp8`) and 2-node 1P(DP8)+1D(DP8) disaggregated PD (`pd_1p1d_dp8`)
# fronted by pure Rust `rsi-pd-router` (`rust_stock` vs `rust_sr_bring`).
set -euo pipefail
SPEC_JSON="${1:?Usage: a5_dsv41_cc_ladder.sh <run_spec.json>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="${LAB_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
KIT="${KIT:-$(cd "$LAB_ROOT/.." && pwd)}"
NERDCTL="${NERDCTL:-${KIT}/bin/nerdctl}"
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"
python3 -m infer_rsi.cli ops verify-spec "$SPEC_JSON" --script-id a5_dsv41_cc_ladder --repo-root "$LAB_ROOT"

eval "$(python3 - "$SPEC_JSON" <<'PY'
import json, shlex, sys
s = json.load(open(sys.argv[1]))
keys = ("run_id","mode","img","git_sha","node_id","local_ip","nic_name","peer_ip","peer_base_port","port","base_port",
        "model_dir","served_model","rs_mode","rs_bin","auto_sjf_priority","sched_policy","prefill_mbt","prefill_mns",
        "cache_dir","out_dir","archive_dir","topology",
        "stage_label","ccv2_requests","ccv2_concurrency","ccv2_concurrency_per_die","ccv2_rounds","ccv2_warmup",
        "mooncake_trace","dspark_tokens","max_model_len","subsets")
for k in keys:
    print(f"{k.upper()}={shlex.quote(str(s.get(k, '')))}")
PY
)"

CONTAINER_PREFIX="${CONTAINER_PREFIX:-ccbench-a5-dsv41}"
CNAME="${CONTAINER_PREFIX}-${RUN_ID}"
RS_PID=""
cleanup() {
  [ "${MODE:-}" = "pd_decode_dp8" ] && [ -n "${OUT_DIR:-}" ] && touch "$OUT_DIR/stop_prefill" 2>/dev/null || true
  [ -n "${RS_PID:-}" ] && kill -0 "$RS_PID" 2>/dev/null && { kill "$RS_PID" 2>/dev/null || true; sleep 0.5; kill -9 "$RS_PID" 2>/dev/null || true; }
  "$NERDCTL" stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  "$NERDCTL" rm -f "$CNAME" >/dev/null 2>&1 || true
  echo "CLEANED_${CNAME}_OK $(date -Is)"
}
_RSI_T0="$(date +%s)"
trap '_rsi_rc=$?; _rsi_dt=$(( ($(date +%s) - _RSI_T0) * 1000 )); python3 -m infer_rsi.ops.tool_kb_profiler record --tool a5_dsv41_cc_ladder --exit-code "$_rsi_rc" --duration-ms "$_rsi_dt" >/dev/null 2>&1 || true; cleanup' EXIT

mkdir -p "$OUT_DIR" "$CACHE_DIR" "$ARCHIVE_DIR"
cp -f "$SPEC_JSON" "$OUT_DIR/${RUN_ID}_spec.json"
"$NERDCTL" rm -f "$CNAME" >/dev/null 2>&1 || true

# Start 8-die 950DT container with 256 GiB /dev/shm for shared 189 GiB Engram host table
DEV_ARGS=()
for d in /dev/davinci0 /dev/davinci1 /dev/davinci2 /dev/davinci3 /dev/davinci4 /dev/davinci5 /dev/davinci6 /dev/davinci7 /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc /dev/svm0 /dev/ummu /dev/uburma /dev/ubcore /dev/ubmempfd /dev/ubagg; do
  [ -e "$d" ] && DEV_ARGS+=(--device="$d")
done
VOL_ARGS=()
for p in /usr/local/Ascend/driver /usr/local/Ascend/firmware /usr/local/dcmi /usr/local/sbin/npu-smi /usr/local/bin/npu-smi /etc/ascend_driver.conf /etc/ascend_install.info /etc/ascend_mode /etc/ascend_ub_mode /etc/hccn.conf; do
  [ -e "$p" ] && VOL_ARGS+=(-v "$p:$p:ro")
done
"$NERDCTL" run -d --name "$CNAME" --net=host --ipc=host --privileged --shm-size=256g \
  "${DEV_ARGS[@]}" "${VOL_ARGS[@]}" \
  -v "$MODEL_DIR":/models/dsv41:ro -v "$OUT_DIR":/run_out -v "$CACHE_DIR":/local_cache \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

SERVED="${SERVED_MODEL:-dsv41}"
MAX_LEN="${MAX_MODEL_LEN:-32768}"
DSPARK="${DSPARK_TOKENS:-5}"

"$NERDCTL" exec -e MODE="$MODE" -e RUN_ID="$RUN_ID" -e PORT="$PORT" -e BASE_PORT="$BASE_PORT" \
  -e LOCAL_IP="${LOCAL_IP:-127.0.0.1}" -e NIC_NAME="${NIC_NAME:-eth0}" -e SERVED="$SERVED" \
  -e SCHED_POLICY="${SCHED_POLICY:-}" -e PREFILL_MBT="${PREFILL_MBT:-8192}" -e PREFILL_MNS="${PREFILL_MNS:-16}" \
  -e MAX_LEN="$MAX_LEN" -e DSPARK="$DSPARK" "$CNAME" bash -lc '
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_FASTOKENS=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1600 HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 OMP_PROC_BIND=false OMP_NUM_THREADS=4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True VLLM_CACHE_ROOT=/local_cache/vllm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ "$MODE" = "dp8" ]; then
  vllm serve /models/dsv41 --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED" \
    --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
    --max-model-len "$MAX_LEN" --max-num-batched-tokens 4096 --max-num-seqs 64 \
    --gpu-memory-utilization 0.90 --block-size 128 --quantization deepseek_v4_fp8 \
    --engram-config "{\"cpu_offload\":true,\"dp_shared_memory\":true}" \
    --tokenizer-mode deepseek_v41 --trust-remote-code --no-swa-bounded-replay \
    --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}" \
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK}}" \
    --additional-config "{\"multistream_overlap_shared_expert\":true,\"combine_quant_mode\":4}" \
    > "/run_out/${RUN_ID}_server.log" 2>&1 &
  for t in $(seq 1 900); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { echo "READY_DSV41_DP8"; exit 0; }; sleep 2; done
  echo "FAIL_DSV41_DP8"; tail -n 50 "/run_out/${RUN_ID}_server.log"; exit 1
elif [ "$MODE" = "pd_prefill_dp8" ] || [ "$MODE" = "pd_decode_dp8" ]; then
  export VLLM_HOST_IP="$LOCAL_IP" HCCL_IF_IP="$LOCAL_IP" GLOO_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME" HCCL_SOCKET_IFNAME="$NIC_NAME"
  export OMP_NUM_THREADS=1 ASCEND_LOCAL_COMM_RES="{\"version\":\"1.3\"}"
  POL=""; [ -n "${SCHED_POLICY:-}" ] && POL="--scheduling-policy ${SCHED_POLICY}"
  for i in 0 1 2 3 4 5 6 7; do
    p=$((BASE_PORT+i))
    if [ "$MODE" = "pd_prefill_dp8" ]; then
      ASCEND_RT_VISIBLE_DEVICES=${i} vllm serve /models/dsv41 --host "$LOCAL_IP" --port "$p" --served-model-name "$SERVED" \
        --data-parallel-size 8 --data-parallel-size-local 1 --data-parallel-rank "$i" --data-parallel-address "$LOCAL_IP" --data-parallel-rpc-port 12321 \
        --tensor-parallel-size 1 --enable-expert-parallel --max-model-len "$MAX_LEN" --max-num-batched-tokens "${PREFILL_MBT:-8192}" --max-num-seqs "${PREFILL_MNS:-16}" $POL \
        --gpu-memory-utilization 0.90 --block-size 128 --attention-backend FLASHMLA_MEGA_ATTN_DSV41 --linear-backend deep_gemm --sparse-indexer-topk-backend deep_select \
        --kernel-config "{\"moe_backend\":\"deep_gemm_mega_moe\"}" --quantization deepseek_v4_fp8 --engram-config "{\"cpu_offload\":true,\"dp_shared_memory\":true}" \
        --tokenizer-mode deepseek_v41 --trust-remote-code --renderer-num-workers 4 --swa-bounded-replay --enforce-eager \
        --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK},\"enforce_eager\":true}" \
        --additional-config "{\"multistream_engram_overlap\":false}" \
        --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_producer\",\"kv_port\":26010}" > "/run_out/${RUN_ID}_p${i}.log" 2>&1 &
    else
      ASCEND_RT_VISIBLE_DEVICES=${i} vllm serve /models/dsv41 --host "$LOCAL_IP" --port "$p" --served-model-name "$SERVED" \
        --data-parallel-size 8 --data-parallel-size-local 1 --data-parallel-rank "$i" --data-parallel-address "$LOCAL_IP" --data-parallel-rpc-port 12321 \
        --tensor-parallel-size 1 --enable-expert-parallel --max-model-len "$MAX_LEN" --max-num-batched-tokens 1024 --max-num-seqs 86 \
        --gpu-memory-utilization 0.92 --block-size 128 --attention-backend FLASHMLA_MEGA_ATTN_DSV41 --linear-backend deep_gemm --sparse-indexer-topk-backend deep_select \
        --kernel-config "{\"moe_backend\":\"deep_gemm_mega_moe\",\"enable_jit_warmup\":false}" --quantization deepseek_v4_fp8 --engram-config "{\"cpu_offload\":true,\"dp_shared_memory\":true}" \
        --tokenizer-mode deepseek_v41 --trust-remote-code --renderer-num-workers 4 --no-swa-bounded-replay \
        --compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_decode_cudagraph_capture_requests\":86}" \
        --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK}}" \
        --additional-config "{\"multistream_engram_overlap\":false,\"combine_quant_mode\":4,\"scheduler_config\":{\"recompute_scheduler_enable\":true}}" \
        --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_consumer\",\"kv_port\":27010}" > "/run_out/${RUN_ID}_d${i}.log" 2>&1 &
    fi
  done
  for i in 0 1 2 3 4 5 6 7; do
    p=$((BASE_PORT+i)); ok=0
    for t in $(seq 1 900); do curl -sf "http://${LOCAL_IP}:${p}/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
    [ "$ok" -eq 1 ] || { echo "FAIL_DSV41_${MODE}_${p}"; tail -n 30 "/run_out/${RUN_ID}_"*.log | tail -n 60; exit 1; }
  done
  echo "READY_DSV41_${MODE}"
fi
'
if [ "$MODE" = "dp8" ]; then
  CCV2_ARGS=(--url "http://127.0.0.1:${PORT}" --model "$SERVED" --model-family deepseek_v41_flash --stage-id "$RUN_ID"
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "atlas_a5_950dt_8die" --num-dies 8
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-64}" --concurrency "${CCV2_CONCURRENCY:-0}" --concurrency-per-die "${CCV2_CONCURRENCY_PER_DIE:-6}"
    --rounds "${CCV2_ROUNDS:-3}" --warmup "${CCV2_WARMUP:-16}" --power-source npu --chip-tag "Ascend950DT"
    --reset-url "http://127.0.0.1:${PORT}" --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  [ -n "${SUBSETS:-}" ] && CCV2_ARGS+=(--subsets "$SUBSETS")
  [ -n "${MOONCAKE_TRACE:-}" ] && [ -f "$MOONCAKE_TRACE" ] && CCV2_ARGS+=(--mooncake-trace "$MOONCAKE_TRACE")
  python3 -m infer_rsi.bench.cc_stage_score "${CCV2_ARGS[@]}"
elif [ "$MODE" = "pd_prefill_dp8" ]; then
  rm -f "$OUT_DIR/stop_prefill"
  touch "$OUT_DIR/prefill_ready"
  echo "PREFILL_WAITING_FOR_DECODE_DONE $(date -Is)"
  while [ ! -f "$OUT_DIR/stop_prefill" ]; do sleep 3; done
  echo "PREFILL_STOP_RECEIVED $(date -Is)"
elif [ "$MODE" = "pd_decode_dp8" ]; then
  echo "DECODE_WAITING_FOR_PREFILL_READY $(date -Is)"
  ok=0; for t in $(seq 1 900); do [ -f "$OUT_DIR/prefill_ready" ] && { ok=1; break; }; sleep 2; done
  [ "$ok" -eq 1 ] || { echo "FAIL_WAIT_PREFILL_READY"; exit 1; }
  P_BASE="${PEER_BASE_PORT:-$BASE_PORT}"
  RP=""; RD=""; RST_ARGS=()
  for i in 0 1 2 3 4 5 6 7; do
    paddr="${PEER_IP}:$((P_BASE+i))"; daddr="${LOCAL_IP}:$((BASE_PORT+i))"
    RP="${RP:+${RP},}${paddr}"; RD="${RD:+${RD},}${daddr}"
    RST_ARGS+=(--reset-url "http://${paddr}" --reset-url "http://${daddr}")
  done
  ROUTER_BIN="${RS_BIN:-${KIT}/bin/rsi-pd-router-c1a8845}"
  if [ "${RS_MODE:-rust_sr_bring}" = "rust_stock" ]; then
    RUST_FLAGS=(--routing-policy least_tokens --link-backoff-secs 15)
  else
    RUST_FLAGS=(--routing-policy p_balanced --min-prefix-hash-bytes 512
      --auto-fanout-concentration 0.40 --auto-fanout-disarm 0.25
      --prefill-affinity-max-slack 4 --prefill-backup-depth 2
      --enable-dual-ledger-prefix --enable-adaptive-prefill-cost
      --link-backoff-secs 15)
    [ "${AUTO_SJF_PRIORITY:-0}" = "1" ] && RUST_FLAGS+=(--auto-sjf-priority)
  fi
  "$ROUTER_BIN" --host 127.0.0.1 --port "$PORT" --prefillers "$RP" --decoders "$RD" \
    "${RUST_FLAGS[@]}" --max-model-len "$MAX_LEN" --max-body-mb 64 --no-timing-log \
    > "$OUT_DIR/${RUN_ID}_router.log" 2>&1 &
  RS_PID=$!
  ok=0; for t in $(seq 1 60); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 1; done
  [ "$ok" -eq 1 ] || { echo "FAIL_ROUTER_BOOT"; tail -n 30 "$OUT_DIR/${RUN_ID}_router.log"; exit 1; }
  echo "READY_DSV41_1P1D_ROUTER_${RS_MODE:-rust_sr_bring}"
  CCV2_ARGS=(--url "http://127.0.0.1:${PORT}" --router-stats-url "http://127.0.0.1:${PORT}/stats"
    --model "$SERVED" --model-family deepseek_v41_flash --stage-id "$RUN_ID"
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "atlas_a5_950dt_16die" --num-dies 16
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-64}" --concurrency "${CCV2_CONCURRENCY:-0}" --concurrency-per-die "${CCV2_CONCURRENCY_PER_DIE:-6}"
    --rounds "${CCV2_ROUNDS:-3}" --warmup "${CCV2_WARMUP:-16}" --power-source npu --chip-tag "Ascend950DT"
    "${RST_ARGS[@]}" --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  [ -n "${SUBSETS:-}" ] && CCV2_ARGS+=(--subsets "$SUBSETS")
  [ -n "${MOONCAKE_TRACE:-}" ] && [ -f "$MOONCAKE_TRACE" ] && CCV2_ARGS+=(--mooncake-trace "$MOONCAKE_TRACE")
  python3 -m infer_rsi.bench.cc_stage_score "${CCV2_ARGS[@]}"
  touch "$OUT_DIR/stop_prefill"
fi
echo "DONE_${RUN_ID}_OK $(date -Is)"
