# 可选参考手册：昇腾 Atlas A3 (`910C`) × `Qwen4-35B-A3B` 最强较稳体验指南

> **适用前提**：仅当 Agent 探测到目标服务器为 **昇腾 Atlas A3（`Ascend 910C`）** 且准备体验或继续调优 **`Qwen4-35B-A3B`** 时查阅本手册；若您使用的是 Atlas A5、NVIDIA GPU（H100 / B200 / 5090）或其他模型，请跳过本页，直接结合 `open-op-wiki/wiki/hardware/` 与 `infer-rsi hardware-sizing` 生成适配该硬件的调优方案。

## 1. 实测验证的稳定环境基线（供 Agent 自动核对与升级参考）

| 组件 | 推荐基线 | 排雷要点 |
| :--- | :--- | :--- |
| **硬件** | Atlas A3（`Ascend 910C`，64 GiB HBM/Die，4 卡/8 卡/16 卡均可） | 单卡 `TP=1` 即可完整承载 `Qwen4-35B-A3B` W4A8；建议宿主机内存 `>= 512 GiB` |
| **HDK 驱动与固件** | **Driver `25.5.1+` / `26.1.3`** + 匹配固件版本 | 若驱动较旧需升级，请先参考 `open-op-wiki/playbooks/ascend-a3-hdk-upgrade.md`（先固件后驱动，重启需预留 ~8–10 分钟） |
| **推理容器栈** | **CANN `9.3.0` + `vLLM 0.35.0` + `vLLM-Ascend` 纯原生栈** | 强烈建议关闭退场的 `npugraph_ex`（`enable_npugraph_ex: false`），原生 `FULL_DECODE_ONLY` ACLGraph 抓图仅需 `4s`（快 `10.25×`）且已通过 `30,000/30,000` 零错长稳 |
| **优化代码分支** | [`pbhfcycssjlmm/vllm-ascend@a3/qwen4-35b-a3b`](https://github.com/pbhfcycssjlmm/vllm-ascend/tree/a3/qwen4-35b-a3b) | Fork 后在自己仓库拉 `<机型>/<模型名>` 分支；进入容器执行 `python3 qwen4_a3_opt/apply_all.py` 一键打入无损补丁 |

## 2. 推荐优先体验的「最强较稳版本」配置

1. **安装本仓通用 SDK 与编译纯 Rust PD 网关**：
   ```bash
   pip install -e ./.
   cargo build --release --manifest-path router/Cargo.toml
   ```
2. **容器内打入无损优化补丁**：
   ```bash
   python3 /path/to/vllm-ascend/qwen4_a3_opt/apply_all.py
   ```
3. **启动推荐稳定拓扑（如 8 卡 `4P+4D` 或 16 卡 `8P+8D`，或 4 卡 `2P+2D`/`3P+1D`）**：
   - 完整环境变量（含 `ACLNN_CACHE_LIMIT=2048` 防泄漏、`VLLM_KV_CACHE_LAYOUT=BLHNC`、认证无损 5-Pack `O27E..O30A`）、`vllm serve` 启动参数（含 `--tool-call-parser qwen3_coder` 双侧对称开启）以及 `O31-V2` / `O35 kv_both` / Level-1 休眠 / L2 Host DRAM KV 池按需进阶开关，详见：
     👉 [`vllm-ascend@a3/qwen4-35b-a3b: qwen4_a3_opt/README.md`](https://github.com/pbhfcycssjlmm/vllm-ascend/blob/a3/qwen4-35b-a3b/qwen4_a3_opt/README.md)
4. **启动纯 Rust 双账本自适应路由网关（`proxy_rs V2.14` · 零手调 `skew` + `1M` 防打挂 + 短长泳道隔离）**：
   ```bash
   ./router/target/release/rsi-pd-router \
     --host 0.0.0.0 --port 18510 \
     --prefillers 127.0.0.1:21700,127.0.0.1:21710,... \
     --decoders   127.0.0.1:21740,127.0.0.1:21750,... \
     --routing-policy dual_balanced \
     --enable-dual-ledger-prefix --enable-adaptive-prefill-cost --p-chunk-prefix-bytes 2048 \
     --enable-adaptive-decode-slack --decode-tpot-slo-ms 30 \
     --max-model-len 1048576 --long-request-token-threshold 131072 --long-request-p-slots 1 --long-request-max-inflight 2
   ```
   > **统一 `1M` 上下文规范**：所有 A3/A5 生产节点默认按模型原生能力统一配置 **`--max-model-len 1048576`（`1M`）**，配套强制开启 `--enable-chunked-prefill`（对齐 `mamba_block_size`）、网关前置 `>1M` HTTP 400 拦截及短长泳道隔离，防止多轮 Agent 撞 64K 墙或单条巨请求打挂同卡服务。
5. **一键热身与场景体验**：
   ```bash
   infer-rsi ops warmup --url http://127.0.0.1:18510 --model qwen4-35b-a3b --preset agent
   infer-rsi ops live-dashboard --router-url http://127.0.0.1:18510 --host 0.0.0.0 --port 18610
   ```
