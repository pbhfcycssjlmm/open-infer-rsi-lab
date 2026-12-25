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
import json, shlex, sys
s = json.load(open(sys.argv[1]))
for k in ("run_id","node_id","mode","img","va_tar","git_sha","port","base_port","sched_policy","rs_mode","rs_bin","sweeps","enable_slice_priority","poisson_qps","rebind_instance","rebind_port","rebind_from","rebind_to","cache_dir","out_dir","archive_dir","topology","use_opt","ec_cpu_bytes","bench_mode","stage_label","ccv2_requests","ccv2_concurrency","ccv2_rounds","ccv2_warmup","mooncake_trace"):
    v = s.get(k, "")
    print(f"{k.upper()}={shlex.quote(str(v))}")
PY
)"

CNAME="ccbench-a5-${NODE_ID}-${RUN_ID}"
HOST_IP="$(ip -4 -o addr show | awk '$4 ~ /^192\.168\./ {split($4,a,"/"); print a[1]; exit}')"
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

EXTRA_VOLS=""
for p in /etc/ascend_driver.conf /etc/ascend_install.info /etc/ascend_mode /etc/ascend_ub_mode /etc/hccn.conf /usr/local/bin/npu-smi /usr/local/sbin/npu-smi; do
  [ -e "$p" ] && EXTRA_VOLS="$EXTRA_VOLS -v $p:$p:ro"
done
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true; docker rm -f "$CNAME" >/dev/null 2>&1 || true
docker run -d --name "$CNAME" --net=host --ipc=host --privileged \
  --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro $EXTRA_VOLS \
  -v /mnt/sfs_turbo/models:/models:ro -v "$KIT":/a5_kit -v "$CACHE_DIR":/local_cache \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

docker exec -e HOST_IP="$HOST_IP" -e KIT="$KIT" -e MODE="$MODE" -e USE_OPT="$USE_OPT" -e VA_TAR="$VA_TAR" \
  -e PORT="$PORT" -e BASE_PORT="$BASE_PORT" -e SCHED_POLICY="$SCHED_POLICY" -e OUT_DIR="$OUT_DIR" -e RUN_ID="$RUN_ID" -e EC_CPU_BYTES="$EC_CPU_BYTES" \
  "$CNAME" bash -lc '
set -euo pipefail
export SOC_VERSION=ascend950dt_9582 OMP_NUM_THREADS=4 GBSA_PAGE_SIZE=128 ASCEND_ENABLE_USE_FABRIC_MEM=1 HCCL_BUFFSIZE=1024
export ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TASK_QUEUE_ENABLE=1 VLLM_HOST_IP="$HOST_IP" VLLM_KV_CACHE_LAYOUT=BLHNC HCCL_IF_IP=127.0.0.1
export TRITON_CACHE_DIR=/local_cache/triton TORCH_EXTENSIONS_DIR=/local_cache/torch_ext
if [ "$USE_OPT" = "1" ]; then
  tar -xzf "$VA_TAR" -C /vllm-workspace/vllm-ascend vllm_ascend
  export VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1 VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS=1024
  export VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1 VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1 VLLM_ASCEND_MOONCAKE_KV_BOTH=1
  python3 - <<PYEOF
from vllm_ascend.models.qwen4_exp.opt_config import hc_decomposed_prefill_min_rows
print("[HW_PROFILE_VERIFY] prefill_min_rows=", hc_decomposed_prefill_min_rows(), flush=True)
PYEOF
fi
LOGD="/a5_kit/${OUT_DIR#${KIT:-/mnt/sfs_turbo/kit_root}/}"; mkdir -p "$LOGD"
POL=""; [ -n "$SCHED_POLICY" ] && POL="--scheduling-policy $SCHED_POLICY"
EC_ARG=""; [ -n "$EC_CPU_BYTES" ] && [ "$EC_CPU_BYTES" != "0" ] && EC_ARG="--ec-transfer-config {\"ec_connector\":\"ECCPUConnector\",\"ec_role\":\"ec_both\",\"ec_connector_extra_config\":{\"ec_cpu_bytes\":${EC_CPU_BYTES}}}"
COMMON="--trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --enable-chunked-prefill --enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 --engram-config {\"cpu_offload\":false,\"dp_shared_memory\":false} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":2} $POL $EC_ARG"
if [ "$MODE" = "dp8" ]; then
  ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true}}"
  [ "$USE_OPT" = "1" ] && { export VLLM_ASCEND_MTP_W8A8_LM_HEAD=1; ADD="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true},\"weight_nz_mode\":2}"; }
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_CACHE_ROOT=/local_cache/vllm \
  vllm serve /models/Qwen4-35B-A3B-w4a8-mxfp --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" \
    -dp 8 --enable-expert-parallel $COMMON --max-num-seqs 128 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 \
    --additional-config "$ADD" --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}" \
    > "$LOGD/${RUN_ID}_server.log" 2>&1 &
  PORTS=("$PORT")
else
  PORTS=()
  for i in 0 1 2 3 4 5 6 7; do
    p=$((BASE_PORT+i)); PORTS+=("$p"); kp=$((BASE_PORT-1000+i*10))
    if [ "$i" -lt 3 ]; then role=kv_producer; eid="p${i}"; lmh=0; mns=64; mbt=16384; extra="--enforce-eager --additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":false},\"weight_nz_mode\":2}"
    elif [ "$i" -lt 6 ]; then role=kv_both; eid="b$((i-3))"; lmh=1; mns=128; mbt=16384; extra="--additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":true},\"weight_nz_mode\":2,\"multistream_overlap_shared_expert\":true} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}"
    else role=kv_consumer; eid="d$((i-6))"; lmh=1; mns=128; mbt=8192; extra="--additional-config {\"ascend_compilation_config\":{\"enable_npugraph_ex\":true},\"weight_nz_mode\":2,\"multistream_overlap_shared_expert\":true} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}"; fi
    KV="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"${role}\",\"kv_port\":${kp},\"engine_id\":\"${RUN_ID}_${eid}\",\"kv_connector_extra_config\":{\"transfer_backend\":\"memfabric\",\"memfabric_transfer_protocol\":\"device_urma\",\"prefill\":{\"dp_size\":1,\"tp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1}}}"
    ASCEND_RT_VISIBLE_DEVICES=${i} VLLM_ASCEND_MTP_W8A8_LM_HEAD=${lmh} VLLM_CACHE_ROOT="/local_cache/vllm_${eid}" \
    vllm serve /models/Qwen4-35B-A3B-w4a8-mxfp --served-model-name qwen4-35b-a3b --host 0.0.0.0 --port "$p" $COMMON \
      --max-num-seqs "$mns" --max-num-batched-tokens "$mbt" --gpu-memory-utilization 0.88 $extra --kv-transfer-config "$KV" > "$LOGD/${RUN_ID}_${eid}.log" 2>&1 &
  done
fi
for p in "${PORTS[@]}"; do
  ok=0; for t in $(seq 1 540); do curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
  [ "$ok" -eq 1 ] || { echo "FAIL_ENGINE_${p}"; tail -n 30 "$LOGD/"*.log | tail -n 60; exit 1; }
done
echo "READY_${RUN_ID}_ALL_ENGINES"
'

RESET_URLS="http://127.0.0.1:${PORT}"
if [ "$MODE" = "pd_5p3d" ] || [ "$MODE" = "pd_6p2d" ] || [ "$MODE" = "pd_4p4d" ]; then
  RESET_URLS="$(python3 -c "b=int('$BASE_PORT'); print(','.join(f'http://127.0.0.1:{b+i}' for i in range(8)))")"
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
elif mode == "sr_bring_v6_tight":
    sched = "  schedulers:\n    - instance-role: encode\n      scheduler-name: least-total-load\n    - instance-role: prefill\n      scheduler-name: sr-bring\n      params:\n        max-slack: 2\n        backup-depth: 3\n        max-token-slack: 20000\n        short-prompt-max-load: 24000\n        express-lane-ratio: 0.35\n        express-overflow-load: 96000\n    - instance-role: decode\n      scheduler-name: sr-bring\n      params:\n        max-slack: 2\n        backup-depth: 2\n  remote-schedule:"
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
    --stage-label "${STAGE_LABEL:-$RUN_ID}" --hw-profile "atlas_a5_950dt_8die"
    --image-tag "$IMG" --git-sha "$GIT_SHA" --topology "$TOPOLOGY"
    --requests "${CCV2_REQUESTS:-48}" --concurrency "${CCV2_CONCURRENCY:-16}"
    --rounds "${CCV2_ROUNDS:-2}" --warmup "${CCV2_WARMUP:-4}"
    --power-source npu --chip-tag "Ascend950DT"
    --archive-dir "$ARCHIVE_DIR" --out "$OUT_DIR/${RUN_ID}.json")
  IFS="," read -r -a _RU_ARR <<< "$RESET_URLS"
  for _ru in "${_RU_ARR[@]}"; do [ -n "$_ru" ] && CCV2_ARGS+=(--reset-url "$_ru"); done
  [ -n "${MOONCAKE_TRACE:-}" ] && [ -f "$MOONCAKE_TRACE" ] && CCV2_ARGS+=(--mooncake-trace "$MOONCAKE_TRACE")
  [ -n "${REBIND_INSTANCE:-}" ] && CCV2_ARGS+=(--rebind-admin-url "http://127.0.0.1:${PORT}" --rebind-instance "$REBIND_INSTANCE" --rebind-port "$REBIND_PORT" --rebind-from-role "${REBIND_FROM:-prefill}" --rebind-to-role "${REBIND_TO:-decode}")
  python3 -m infer_rsi.bench.cc_stage_score "${CCV2_ARGS[@]}"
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
