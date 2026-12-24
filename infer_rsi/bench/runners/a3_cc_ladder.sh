#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner (`a3_cc_ladder`): Parameterized Atlas A3 (910C) 8-Die CC-Bench v1.1 Runner.
# Driven strictly by an archived JSON Run-Spec (zero ad-hoc launch scripts).
set -euo pipefail
SPEC_JSON="${1:?Usage: a3_cc_ladder.sh <run_spec.json>}"
LAB_ROOT="${LAB_ROOT:-/root/lzp_r11/open-infer-rsi-lab}"
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"

eval "$(python3 - "$SPEC_JSON" <<'PY'
import json, shlex, sys
s = json.load(open(sys.argv[1]))
for k in ("run_id","mode","img","va_tar","git_sha","devs","npu_ids","port","base_port","sched_policy","rs_mode","rs_bin","sweeps","enable_slice_priority","cache_dir","out_dir","archive_dir","topology","use_opt","model_dir"):
    v = s.get(k, "")
    print(f"{k.upper()}={shlex.quote(str(v))}")
PY
)"

CNAME="lzp-w2-a3-${RUN_ID}"
cleanup() {
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
  echo "CLEANED_${CNAME}_OK $(date -Is)"
}
trap cleanup EXIT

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

DEV_ARGS=()
for d in ${DEVS//,/ }; do DEV_ARGS+=(--device "/dev/davinci${d}"); done
EXTRA_VOLS=""
for p in /etc/ascend_install.info /etc/hccn.conf /usr/local/sbin/npu-smi /usr/local/bin/npu-smi; do
  [ -e "$p" ] && EXTRA_VOLS="$EXTRA_VOLS -v $p:$p:ro"
done
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true; docker rm -f "$CNAME" >/dev/null 2>&1 || true
docker run -d --name "$CNAME" --net=host --ipc=host --privileged --shm-size=64g \
  "${DEV_ARGS[@]}" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro $EXTRA_VOLS \
  -v "$MODEL_DIR":/models/qwen4:ro -v "$OUT_DIR":/run_out -v "$CACHE_DIR":/local_cache \
  -v "$LAB_ROOT":/lab_root:ro -v "$(dirname "$VA_TAR")":/va_stage:ro \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

docker exec -e MODE="$MODE" -e USE_OPT="$USE_OPT" -e VA_TAR="/va_stage/$(basename "$VA_TAR")" \
  -e DEVS="$DEVS" -e PORT="$PORT" -e SCHED_POLICY="$SCHED_POLICY" -e RUN_ID="$RUN_ID" "$CNAME" bash -lc '
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export OMP_NUM_THREADS=4 GBSA_PAGE_SIZE=128 ASCEND_ENABLE_USE_FABRIC_MEM=1 HCCL_BUFFSIZE=1024 HCCL_IF_IP=127.0.0.1
export ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072 VLLM_KV_CACHE_LAYOUT=BLHNC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_CACHE_DIR=/local_cache/triton VLLM_CACHE_ROOT=/local_cache/vllm
if [ "$USE_OPT" = "1" ]; then
  tar -xzf "$VA_TAR" -C /vllm-workspace/vllm-ascend vllm_ascend
  export VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE=1 VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1
  export VLLM_ASCEND_QSA_META_TRITON=1 VLLM_ASCEND_MTP_W8A8_LM_HEAD=1 VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1
fi
POL=""; [ -n "$SCHED_POLICY" ] && POL="--scheduling-policy $SCHED_POLICY"
COMMON="--trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":false,\"dp_shared_memory\":false} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":2} $POL"
ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}}"
ASCEND_RT_VISIBLE_DEVICES="$DEVS" \
vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" \
  -dp 8 --enable-expert-parallel $COMMON --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.88 \
  --additional-config "$ADD" --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64]}" \
  > "/run_out/${RUN_ID}_server.log" 2>&1 &
ok=0; for t in $(seq 1 480); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
[ "$ok" -eq 1 ] || { echo "FAIL_A3_ENGINE_${PORT}"; tail -n 40 "/run_out/${RUN_ID}_server.log"; exit 1; }
echo "READY_A3_${RUN_ID}"
'

EXTRA_SWEEP=()
[ "$ENABLE_SLICE_PRIORITY" = "True" ] || [ "$ENABLE_SLICE_PRIORITY" = "true" ] || [ "$ENABLE_SLICE_PRIORITY" = "1" ] && EXTRA_SWEEP+=(--enable-slice-priority)
python3 -m infer_rsi.bench.cc_fair_sweep --url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b \
  --tag "$RUN_ID" --hw-profile "atlas_a3_910c_8die" --image-tag "$IMG" --git-sha "$GIT_SHA" \
  --topology "$TOPOLOGY" --chip-tag "Ascend910" --npu-ids "$NPU_IDS" --sweeps "$SWEEPS" \
  --reset-urls "http://127.0.0.1:${PORT}" --params-json "$(cat "$SPEC_JSON")" \
  --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json" "${EXTRA_SWEEP[@]}"
echo "DONE_A3_${RUN_ID}_OK $(date -Is)"
