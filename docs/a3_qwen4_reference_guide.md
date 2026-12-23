# 可选参考手册：昇腾 Atlas A3 (`910C`) × `Qwen4-35B-A3B` 最强较稳体验指南

> **适用前提**：仅当 Agent 探测到目标服务器为 **昇腾 Atlas A3（`Ascend 910C`）** 且准备体验或继续调优 **`Qwen4-35B-A3B`** 时查阅本手册；若您使用的是 Atlas A5、NVIDIA GPU（H100 / B200 / 5090）或其他模型，请跳过本页，直接结合 `open-op-wiki/wiki/hardware/` 与 `infer-rsi hardware-sizing` 生成适配该硬件的调优方案。

## 1. 实测验证的稳定环境基线（供 Agent 自动核对与升级参考）

| 组件 | 推荐基线 | 排雷要点 |
| :--- | :--- | :--- |
| **硬件** | Atlas A3（`Ascend 910C`，64 GiB HBM/Die，4 卡/8 卡/16 卡均可） | 单卡 `TP=1` 即可完整承载 `Qwen4-35B-A3B` W4A8；建议宿主机内存 `>= 512 GiB` |
| **HDK 驱动与固件** | **Driver `25.5.1+` / `26.1.3`** + 匹配固件版本 | 若驱动较旧需升级，请先参考 `open-op-wiki/playbooks/ascend-a3-hdk-upgrade.md`（先固件后驱动，重启需预留 ~8–10 分钟） |
| **推理容器栈** | **CANN `9.3.0` + `vLLM 0.35.0` + `vLLM-Ascend` 纯原生栈** | 强烈建议关闭退场的 `npugraph_ex`（`enable_npugraph_ex: false`），原生 `FULL_DECODE_ONLY` ACLGraph 抓图仅需 `4s`（快 `10.25×`）且已通过 `30,000/30,000` 零错长稳 |
| **优化代码分支** | [`pbhfcycssjlmm/vllm-ascend@a3/qwen4-35b-a3b`](https://github.com/pbhfcycssjlmm/vllm-ascend/tree/a3/qwen4-35b-a3b) | 与 `a5/qwen4-35b-a3b` 统一零差异主线；4 域原生集成在 `vllm_ascend/` 内部（默认全部关闭），容器内 `pip install --no-deps -e .` 即可启用，**无需任何磁盘猴子补丁脚本** |

## 2. 推荐优先体验的「最强较稳版本」配置

1. **安装本仓通用 SDK 与编译纯 Rust PD 网关**：
   ```bash
   pip install -e .
   cargo build --release --manifest-path router/Cargo.toml
   ```
2. **容器内标准可编辑安装原生优化栈（全部开关默认关闭，编译缓存自动按特性哈希隔离）**：
   ```bash
   pip install --no-deps -e /path/to/vllm-ascend
   ```
3. **启动推荐稳定拓扑（如 8 卡 `4P+4D` 或 16 卡 `8P+8D`，或 4 卡 `2P+2D`/`3P+1D`）**：
   - 完整 4 域环境变量（内核融合、投机 MTP 无损量化与纯 P 剪枝、Slab-Packed L2 卸载、弹性 `kv_both`/休眠、`ACLNN_CACHE_LIMIT=2048` 防泄漏、`VLLM_KV_CACHE_LAYOUT=BLHNC`）与 `vllm serve` 启动参数（含 `--tool-call-parser qwen3_coder` 双侧对称开启），详见统一官方配置手册：
     👉 [`vllm-ascend: docs/source/tutorials/models/Qwen4-35B-A3B-Ascend-Opt.md`](https://github.com/pbhfcycssjlmm/vllm-ascend/blob/a3/qwen4-35b-a3b/docs/source/tutorials/models/Qwen4-35B-A3B-Ascend-Opt.md)
4. **启动纯 Rust 双账本自适应路由网关（[`rsi-pd-router` V2.15](../router/README.md) · 热点前缀自动多副本扇出 + 零手调自适应 + `1M` 防打挂 + 短长泳道隔离）**：
   ```bash
   ./router/target/release/rsi-pd-router \
     --host 0.0.0.0 --port 18510 \
     --prefillers 127.0.0.1:21700,127.0.0.1:21710,... \
     --decoders   127.0.0.1:21740,127.0.0.1:21750,... \
     --routing-policy dual_balanced \
     --enable-dual-ledger-prefix --enable-adaptive-prefill-cost --p-chunk-prefix-bytes 2048 \
     --hot-prefix-fanout-reqs 1 \
     --enable-adaptive-decode-slack --decode-tpot-slo-ms 30 \
     --max-model-len 1048576 --long-request-token-threshold 131072 --long-request-p-slots 1 --long-request-max-inflight 2
   ```
   - **16 卡 `8P+8D` 实机实证亮点（`rsi-pd-router V2.15` `--hot-prefix-fanout-reqs 1` vs `V2.14.2`）**：`Auto-B1` 全真混合流零超时吞吐由 `46.5` 跃升至 **`82.88 QPS（+78.2%）`**，车控 `≤350ms` 达标吞吐由 `0` 突破至 **`18.84 QPS`**，4/6 路 720P 多图并发 `c=16` TTFT P50 分别下降 **`-29.8%`（`888.6→624.1ms`）与 `-36.9%`（`1,047.5→661.2ms`）**；叠加网关“强约束极速档 + 零调用/假完成自动降级思考档”策略，`Auto-T5` 200 题车控 AST 达成 **`200/200（100.0%）`、0 幻觉、端到端 P50 `687 ms`（较纯思考档快 `-55%`）**。
   > **统一 `1M` 上下文规范**：所有 A3/A5 生产节点默认按模型原生能力统一配置 **`--max-model-len 1048576`（`1M`）**，配套强制开启 `--enable-chunked-prefill`（对齐 `mamba_block_size`）、网关前置 `>1M` HTTP 400 拦截及短长泳道隔离，防止多轮 Agent 撞 64K 墙或单条巨请求打挂同卡服务。
5. **一键热身与场景体验**：
   ```bash
   infer-rsi ops warmup --url http://127.0.0.1:18510 --model qwen4-35b-a3b --preset agent
   infer-rsi elastic dashboard --router-url http://127.0.0.1:18510 --host 0.0.0.0 --port 18610
   ```
