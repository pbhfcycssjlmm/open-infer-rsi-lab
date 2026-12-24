#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Official Registered Runner (`a5_2die_reprofile_ab`): Parameterized Atlas A5 2-Die Control vs Candidate
# Kernel A/B + L1 Greedy/Long-Gen Parity + 4-Regime Full-Length Warmup Re-Profile Runner.
set -euo pipefail
SPEC_JSON="${1:?Usage: a5_2die_reprofile_ab.sh <run_spec.json>}"
KIT="${KIT:-/mnt/sfs_turbo/lzp_w2_qwen4_a5}"
LAB_ROOT="${LAB_ROOT:-$KIT/open-infer-rsi-lab}"
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH="$LAB_ROOT:${PYTHONPATH:-}"

eval "$(python3 - "$SPEC_JSON" <<'PY'
import json, shlex, sys
s = json.load(open(sys.argv[1]))
for k in ("run_id","node_id","ctrl_die","cand_die","img","ctrl_tar","cand_tar","ctrl_port","cand_port","mtp_tokens","regimes","cache_dir","out_dir","archive_dir","extra_env"):
    print(f"{k.upper()}={shlex.quote(str(s.get(k, '')))}")
PY
)"

CNAME="lzp-w2-a5-${NODE_ID}-${RUN_ID}"
cleanup() {
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
  echo "CLEANED_${CNAME}_OK $(date -Is)"
}
trap cleanup EXIT

SMI_OUT="$(npu-smi info)"
for d in "$CTRL_DIE" "$CAND_DIE"; do
  grep -Eq "No running processes found in NPU ${d}( |$)" <<< "$SMI_OUT" || { echo "ABORT: #${NODE_ID} Die ${d} busy"; exit 1; }
done
mkdir -p "$OUT_DIR" "$CACHE_DIR/ctrl" "$CACHE_DIR/cand" "$ARCHIVE_DIR"
find "$CACHE_DIR" -name '*lock*' -delete 2>/dev/null || true
cp -f "$SPEC_JSON" "$OUT_DIR/${RUN_ID}_spec.json"

EXTRA_VOLS=""
for p in /etc/ascend_driver.conf /etc/ascend_install.info /etc/ascend_mode /etc/ascend_ub_mode /etc/hccn.conf /usr/local/bin/npu-smi /usr/local/sbin/npu-smi; do
  [ -e "$p" ] && EXTRA_VOLS="$EXTRA_VOLS -v $p:$p:ro"
done
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true; docker rm -f "$CNAME" >/dev/null 2>&1 || true
docker run -d --name "$CNAME" --net=host --ipc=host --privileged \
  --device="/dev/davinci${CTRL_DIE}" --device="/dev/davinci${CAND_DIE}" \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro $EXTRA_VOLS \
  -v /mnt/sfs_turbo/models:/models:ro -v "$KIT":/a5_kit -v "$CACHE_DIR":/local_cache \
  --entrypoint tail "$IMG" -f /dev/null >/dev/null

boot_side() {
  local side="$1" die="$2" tarf="$3" port="$4"
  docker exec -d -e SIDE="$side" -e DIE="$die" -e TARF="$tarf" -e PORT="$port" \
    -e MTP_TOKENS="$MTP_TOKENS" -e OUT_DIR="$OUT_DIR" -e RUN_ID="$RUN_ID" -e EXTRA_ENV="$EXTRA_ENV" "$CNAME" bash -lc '
set -euo pipefail
mkdir -p "/tmp/va_${SIDE}"
cp -a /vllm-workspace/vllm-ascend/vllm_ascend "/tmp/va_${SIDE}/"
[ -n "$TARF" ] && tar -xzf "$TARF" -C "/tmp/va_${SIDE}" vllm_ascend
export PYTHONPATH="/tmp/va_${SIDE}:${PYTHONPATH:-}"
export SOC_VERSION=ascend950dt_9582 ASCEND_RT_VISIBLE_DEVICES="$DIE" OMP_NUM_THREADS=4 GBSA_PAGE_SIZE=128
export ASCEND_ENABLE_USE_FABRIC_MEM=1 HCCL_BUFFSIZE=1024 ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TASK_QUEUE_ENABLE=1 VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1 VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS=1024 VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1
export VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1 VLLM_ASCEND_MTP_W8A8_LM_HEAD=1
export TRITON_CACHE_DIR="/local_cache/${SIDE}/triton" VLLM_CACHE_ROOT="/local_cache/${SIDE}/vllm" TORCH_EXTENSIONS_DIR="/local_cache/${SIDE}/ext"
[ -n "$EXTRA_ENV" ] && eval "export $EXTRA_ENV"
LOGD="/a5_kit/${OUT_DIR#${KIT:-/mnt/sfs_turbo/lzp_w2_qwen4_a5}/}"; mkdir -p "$LOGD"
vllm serve /models/Qwen4-35B-A3B-w4a8-mxfp --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "$PORT" \
  --trust-remote-code --quantization ascend --dtype bfloat16 -tp 1 --max-model-len 32768 --max-num-seqs 128 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.88 --enable-chunked-prefill --enable-prefix-caching \
  --enable-mamba-shared-prefix-checkpoint --mamba-ssm-cache-dtype bfloat16 \
  --engram-config "{\"cpu_offload\":false,\"dp_shared_memory\":false}" \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}" \
  --additional-config "{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true},\"weight_nz_mode\":2,\"multistream_overlap_shared_expert\":true}" \
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16,32,64,96,128]}" \
  > "$LOGD/${RUN_ID}_${SIDE}.log" 2>&1
'
}
boot_side ctrl "$CTRL_DIE" "$CTRL_TAR" "$CTRL_PORT"
boot_side cand "$CAND_DIE" "$CAND_TAR" "$CAND_PORT"
for p in "$CTRL_PORT" "$CAND_PORT"; do
  ok=0; for t in $(seq 1 360); do curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
  [ "$ok" -eq 1 ] || { echo "FAIL_2DIE_${p}"; tail -n 30 "$OUT_DIR/"*.log | tail -n 60; exit 1; }
done
echo "READY_2DIE_${RUN_ID}"

python3 - "$CTRL_PORT" "$CAND_PORT" "$OUT_DIR" "$RUN_ID" "$SPEC_JSON" "$ARCHIVE_DIR" <<'PY'
import json, sys, urllib.request
from pathlib import Path
from infer_rsi.ops.run_archive import archive_run_manifest
c_port, k_port, out_dir, run_id, spec_path, arch = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), sys.argv[6]
def ask(port, prompt, max_toks):
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_toks, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=180).read())["choices"][0]["message"]["content"]
long_prompts = [
    "Write a detailed step-by-step technical derivation of FlashAttention tiling and online softmax stability with equations and complexity analysis.",
    "Explain the complete lifecycle of HTTP/3 QUIC connection migration, 0-RTT handshakes, congestion control, and loss recovery in 6 numbered sections.",
    "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering, explain false sharing mitigation, and prove linearizability.",
    "Analyze prefix-cache-aware prefill/decode disaggregation in hybrid linear-attention and sparse-attention transformer serving systems.",
]
matches = []
for i, p in enumerate(long_prompts):
    a, b = ask(c_port, p, 256), ask(k_port, p, 256)
    matches.append({"idx": i, "exact": a == b, "len_ctrl": len(a), "len_cand": len(b)})
    print(f"[PARITY] idx={i} exact={a==b} len={len(a)}/{len(b)}", flush=True)
exact_n = sum(1 for m in matches if m["exact"])
res = {"run_id": run_id, "long_gen_exact": f"{exact_n}/{len(matches)}", "matches": matches}
(out_dir / f"{run_id}_parity.json").write_text(json.dumps(res, indent=2) + "\n")
archive_run_manifest(run_id=run_id, script_id="a5_2die_reprofile_ab", code_provenance={"repo": "vllm-ascend", "branch": "perf/qsa-draft-decode-metadata-update"}, hardware_fingerprint={"hardware_profile": "atlas_a5_950dt_2die", "image_tag": json.loads(spec_path.read_text())["img"], "model_id": "qwen4-35b-a3b"}, params_snapshot=json.loads(spec_path.read_text()), result_summary=res, archive_dir=arch)
PY
python3 -m infer_rsi.bench.reprofile_4regime --url "http://127.0.0.1:${CTRL_PORT}" --model qwen4-35b-a3b --regimes "$REGIMES" --output-json "$OUT_DIR/${RUN_ID}_ctrl_reprof.json"
python3 -m infer_rsi.bench.reprofile_4regime --url "http://127.0.0.1:${CAND_PORT}" --model qwen4-35b-a3b --regimes "$REGIMES" --output-json "$OUT_DIR/${RUN_ID}_cand_reprof.json"
echo "DONE_2DIE_${RUN_ID}_OK $(date -Is)"
