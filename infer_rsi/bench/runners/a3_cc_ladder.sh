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
import json, shlex, sys
s = json.load(open(sys.argv[1]))
for k in ("run_id","mode","img","va_tar","git_sha","devs","npu_ids","port","base_port","sched_policy","rs_mode","rs_bin","sweeps","enable_slice_priority","cache_dir","out_dir","archive_dir","topology","use_opt","model_dir","bench_mode","stage_label","ccv2_requests","ccv2_concurrency","ccv2_rounds","ccv2_warmup","mooncake_trace","rebind_instance","rebind_port","rebind_from","rebind_to"):
    v = s.get(k, "")
    print(f"{k.upper()}={shlex.quote(str(v))}")
PY
)"

CNAME="ccbench-a3-${RUN_ID}"
RS_PID=""
cleanup() {
  [ -n "${RS_PID:-}" ] && kill -0 "$RS_PID" 2>/dev/null && { kill "$RS_PID" 2>/dev/null || true; sleep 0.5; kill -9 "$RS_PID" 2>/dev/null || true; }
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
  -e DEVS="$DEVS" -e PORT="$PORT" -e BASE_PORT="$BASE_PORT" -e SCHED_POLICY="$SCHED_POLICY" -e RUN_ID="$RUN_ID" "$CNAME" bash -lc '
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export OMP_NUM_THREADS=4 GBSA_PAGE_SIZE=128 ASCEND_ENABLE_USE_FABRIC_MEM=1 HCCL_BUFFSIZE=1024 HCCL_IF_IP=127.0.0.1
export ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072 VLLM_KV_CACHE_LAYOUT=BLHNC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_CACHE_DIR=/local_cache/triton VLLM_CACHE_ROOT=/local_cache/vllm
if [ "$USE_OPT" = "1" ]; then
  tar -xzf "$VA_TAR" -C /vllm-workspace/vllm-ascend vllm_ascend
  export VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE=1 VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1
  export VLLM_ASCEND_QSA_META_TRITON=1 VLLM_ASCEND_MTP_W8A8_LM_HEAD=1 VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1 VLLM_ASCEND_MOONCAKE_KV_BOTH=1
fi
POL=""; [ -n "$SCHED_POLICY" ] && POL="--scheduling-policy $SCHED_POLICY"
ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}}"
if [ "$MODE" = "dp8" ]; then
  COMMON="--trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":false,\"dp_shared_memory\":false} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":2} $POL"
  ASCEND_RT_VISIBLE_DEVICES="$DEVS" \
  vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" \
    -dp 8 --enable-expert-parallel $COMMON --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.88 \
    --additional-config "$ADD" --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64]}" \
    > "/run_out/${RUN_ID}_server.log" 2>&1 &
  PORTS=("$PORT")
else
  IFS="," read -r -a DEV_ARR <<< "$DEVS"
  COMMON="--trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":true,\"dp_shared_memory\":false} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":2} $POL"
  PORTS=()
  for i in 0 1 2 3 4 5 6 7; do
    p=$((BASE_PORT+i)); PORTS+=("$p"); kp=$((37500+i*10)); dev="${DEV_ARR[$i]}"
    if [ "$i" -lt 3 ]; then role=kv_producer; eid="p${i}"; mbt=8192; extra="--enforce-eager --additional-config $ADD"
    elif [ "$i" -lt 6 ]; then role=kv_both; eid="b$((i-3))"; mbt=8192; extra="--additional-config $ADD --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64]}"
    else role=kv_consumer; eid="d$((i-6))"; mbt=4096; extra="--additional-config $ADD --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,48,64]}"; fi
    KV="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"${role}\",\"kv_port\":${kp},\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"kv_lease_duration\":120}}"
    ASCEND_RT_VISIBLE_DEVICES="${dev}" VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
    vllm serve /models/qwen4 --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$p" $COMMON \
      --max-num-seqs 64 --max-num-batched-tokens "$mbt" --gpu-memory-utilization 0.90 $extra --kv-transfer-config "$KV" > "/run_out/${RUN_ID}_${eid}.log" 2>&1 &
  done
fi
for p in "${PORTS[@]}"; do
  ok=0; for t in $(seq 1 480); do curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
  [ "$ok" -eq 1 ] || { echo "FAIL_A3_ENGINE_${p}"; tail -n 30 "/run_out/"*.log | tail -n 60; exit 1; }
done
echo "READY_A3_${RUN_ID}"
'

RESET_URLS="http://127.0.0.1:${PORT}"
if [ "$MODE" = "pd_5p3d" ]; then
  RESET_URLS="$(python3 -c "b=int('$BASE_PORT'); print(','.join(f'http://127.0.0.1:{b+i}' for i in range(8)))")"
  RS_ROOT="/tmp/rs_a3_${RUN_ID}"; rm -rf "$RS_ROOT"; mkdir -p "$RS_ROOT/config/pipelines" "$RS_ROOT/logs"
  cp -a "$RS_KIT/etc/rs_deploy/pipelines/." "$RS_ROOT/config/pipelines/"
  cp "$RS_KIT/etc/rs_deploy/anthropic_error_type_config.yaml" "$RS_KIT/etc/rs_deploy/metrics_config_vllm_0.11.0.yaml" "$RS_ROOT/config/"
  P5="p0#127.0.0.1:$((BASE_PORT)),p1#127.0.0.1:$((BASE_PORT+1)),p2#127.0.0.1:$((BASE_PORT+2)),b0#127.0.0.1:$((BASE_PORT+3)),b1#127.0.0.1:$((BASE_PORT+4))"
  D3="b2#127.0.0.1:$((BASE_PORT+5)),d0#127.0.0.1:$((BASE_PORT+6)),d1#127.0.0.1:$((BASE_PORT+7))"
  "$RS_KIT/bin/rs-config-tool" -name "rs_${RUN_ID}" -template "$RS_KIT/etc/rs_deploy/route-server-template.yaml" -target "$RS_ROOT" \
    -host 127.0.0.1 -port "$PORT" -infer-mode PD -infer-module-version pipeline -static-infos "max_num_seqs#64,api_server_count#1" \
    -prefills "$P5" -decodes "$D3" -log-file-path "$RS_ROOT/logs/route-server.log" >/dev/null
  python3 - "$RS_ROOT" "$RS_MODE" <<'PY'
import pathlib, re, sys
root, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
p = root / "config/pipelines/pd_separate.yaml"
p.write_text(p.read_text().replace("- prefill_prepare_request\n", "- prefill_prepare_request\n          - vllm_ascend_prepare_request\n", 1).replace("type: default_fail", "type: vllm_ascend_fail"))
m = root / "config/metrics_config_vllm_0.11.0.yaml"; m.write_text(m.read_text().replace("collect_from_uniq_ip: true", "collect_from_uniq_ip: false"))
c = root / "config/route-server.yaml"; t = c.read_text()
for pat in (r'(remote-schedule:\n\s+enabled:\s*)true', r'(fake-request:\n\s+enable:\s*)true', r'(enable-trace-token-log:\s*)true'):
    t = re.sub(pat, r'\1false', t)
t = re.sub(r'(level:\s*)info', r'\1warn', t)
if mode == "apc_abc6":
    sched = "  schedulers:\n    - instance-role: encode\n      scheduler-name: least-total-load\n    - instance-role: prefill\n      scheduler-name: apc\n    - instance-role: decode\n      scheduler-name: abc6\n  remote-schedule:"
elif mode == "sr_bring_a3_tuned":
    sched = "  schedulers:\n    - instance-role: encode\n      scheduler-name: least-total-load\n    - instance-role: prefill\n      scheduler-name: sr-bring\n      params:\n        max-slack: 2\n        backup-depth: 2\n        max-token-slack: 8192\n        short-prompt-max-load: 8192\n        express-lane-ratio: 0.20\n        express-overflow-load: 24000\n    - instance-role: decode\n      scheduler-name: sr-bring\n      params:\n        max-slack: 2\n        backup-depth: 2\n  remote-schedule:"
else:
    sched = "  schedulers:\n    - instance-role: encode\n      scheduler-name: least-total-load\n    - instance-role: prefill\n      scheduler-name: sr-bring\n      params:\n        max-slack: 4\n        backup-depth: 2\n        max-token-slack: 30000\n        short-prompt-max-load: 32000\n        express-lane-ratio: 0.40\n        express-overflow-load: 120000\n    - instance-role: decode\n      scheduler-name: sr-bring\n      params:\n        max-slack: 4\n        backup-depth: 2\n  remote-schedule:"
t, n = re.subn(r'  schedulers:\n.*?\n  remote-schedule:', sched, t, flags=re.S); assert n == 1; c.write_text(t)
PY
  ENV_ROUTE_SERVER_CONFIG_PATH="$RS_ROOT/config" ENV_ROUTE_SERVER_LOG_PATH="$RS_ROOT/logs" "$RS_BIN" > "$OUT_DIR/${RUN_ID}_rs.log" 2>&1 &
  RS_PID=$!
  for i in $(seq 1 40); do curl -sf "http://127.0.0.1:${PORT}/cluster/tidal-rebind/status" >/dev/null 2>&1 && break; sleep 0.5; done
  sleep 4
fi

if [ "${BENCH_MODE:-}" = "cc_v2" ]; then
  CCV2_ARGS=(--url "http://127.0.0.1:${PORT}" --model qwen4-35b-a3b --stage-id "$RUN_ID"
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "atlas_a3_910c_8die"
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-48}" --concurrency "${CCV2_CONCURRENCY:-16}"
    --rounds "${CCV2_ROUNDS:-2}" --warmup "${CCV2_WARMUP:-4}"
    --power-source npu --chip-tag "Ascend910" --npu-ids "$NPU_IDS"
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  IFS="," read -r -a _RU_ARR <<< "$RESET_URLS"
  for _ru in "${_RU_ARR[@]}"; do [ -n "$_ru" ] && CCV2_ARGS+=(--reset-url "$_ru"); done
  [ -n "${MOONCAKE_TRACE:-}" ] && [ -f "$MOONCAKE_TRACE" ] && CCV2_ARGS+=(--mooncake-trace "$MOONCAKE_TRACE")
  [ -n "${REBIND_INSTANCE:-}" ] && CCV2_ARGS+=(--rebind-admin-url "http://127.0.0.1:${PORT}" --rebind-instance "$REBIND_INSTANCE" --rebind-port "$REBIND_PORT" --rebind-from-role "${REBIND_FROM:-prefill}" --rebind-to-role "${REBIND_TO:-decode}")
  python3 -m infer_rsi.bench.cc_stage_score "${CCV2_ARGS[@]}"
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
