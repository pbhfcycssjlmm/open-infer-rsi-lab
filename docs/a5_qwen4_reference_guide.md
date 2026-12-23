# 可选参考手册：昇腾 Atlas A5 (`Ascend 950DT`) × `Qwen4-35B-A3B` 全栈优化体验指南

> **适用前提**：当 Agent 探测到目标服务器为 **昇腾 Atlas A5（`Ascend 950DT`，96 GiB HBM/Die）** 且准备部署体验或调优 **`Qwen4-35B-A3B`** 时查阅本手册；若您使用的是 Atlas A3（`910C`），请查阅 [`docs/a3_qwen4_reference_guide.md`](a3_qwen4_reference_guide.md)；若为其他机型/模型，请结合 `open-op-wiki/wiki/hardware/` 与 `infer-rsi hardware-sizing` 生成定制方案。

## 1. 实测验证的稳定环境基线（供 Agent 自检参考）

| 组件 | 推荐基线 | 关键约束与排雷 |
| :--- | :--- | :--- |
| **硬件** | Atlas A5（`Ascend 950DT`，96 GiB HBM/Die，单机 8 卡 `768 GiB HBM`，`1.5 TiB RAM`，8× UB/RoCE） | 单卡 `TP=1` 峰值 `9,439 tok/s/die`（`3.15×` 于 `TP=2`），**8 卡优先 `TP=1 + DP=8` 或 `TP=1` PD 分离** |
| **权重格式** | **`Qwen4-35B-A3B-w4a8-mxfp`**（~44 GiB，原生 MXFP4/MXFP8 混合计算） | 配合 `weight_nz_mode=2` 无损 BF16/MXFP；**严禁**对稠密层再叠在线动态 W8A8（全并发区间反降） |
| **推理容器栈** | **CANN `9.3.0.P253+` + `vLLM / vLLM-Ascend` + `MemFabric Hybrid (DEVICE_URMA)`** | 容器必须加 **`--pid=host`**（使 `cpu_binding.py` 绑定 UB 内核线程 `uvb_poll_window_thread`）；与 A3 不同，A5 默认保持 `enable_npugraph_ex: true` |
| **优化代码分支** | [`pbhfcycssjlmm/vllm-ascend@a5/qwen4-35b-a3b`](https://github.com/pbhfcycssjlmm/vllm-ascend/tree/a5/qwen4-35b-a3b) | Fork 后按 `<机型>/<模型名>` 维护专属分支；容器内执行 `python3 qwen4_a5_opt/apply_all.py` 一键打入 `opt-in` 补丁 |

## 2. 全量无损精度与跨代性能实测摘要

- **全量 2,374 题 MME 严格无损认证**（`enable_thinking=false`，`errors=0`）：
  - Pure Stock 基线：`2,163.47 / 2,800`
  - 5 层无损优化栈（`MTP=1` 两轮复测）：**`2,181.37`**（`+0.83%`）/ **`2,163.05`**（`-0.02%`），`parsed_match = 94.98% / 95.74%`，`first3_match = 86.85% / 86.60%`；
  - 5 层无损优化栈（**`MTP=2`** 直连 0 错复测）：**`2,170.06`**（`+0.30%`），**`parsed_match = 94.44%`**（门禁 `>= 90%`），**`first3_match = 86.73%`**（门禁 `>= 80%`），Yes 率 `32.65% vs 32.81%`。
- **单卡 & 8 卡节点峰值、能效与超长上下文标定**（连续 1s 8 卡实测功耗采样）：
  - 单卡峰值（`short_c384`, `MTP=1`）：**`9,439.4 tok/s/die`**（相对同模型 A3 峰值 **`10.48×`**）；8 卡 `DP=8` 峰值（`c=3,072`）：**`71,598.5 tok/s`**（`94.8%` 线性扩展），能效峰值 **`13.18M tok/MW`（`0.0759 J/tok`）**；
  - 单卡 `19K → 246K` (`~256K`, `MTP=2`) 超长文标定：`246.1K` TTFT 仅 `12.66 s`（`19.4K in_tok/s`），全区间保持 **`O(1)` 恒定解码 `3.88–4.53 ms/tok（220–258 tok/s/u）`** 与 **`21/21 (100%)` 捞针无损**；
  - `MTP=2` vs `MTP=1` 并发交叉点在 **`~100–120 req/die`**：在线 SLA 区间（`c=1` `169.4 tok/s/u`、`<=96 req/die`）选 `MTP=2`；超并发离线批处理（`c=1,024..3,072`）选 `MTP=1`。
- **8 卡 Suite 2 3/3 全 SLA 通关帕累托选型（严格同源：`In-HBM PLE + 前缀亲和 + 65K`）**：

| 业务场景（Suite 2 全量, `err=0`） | 推荐 8 卡架构 | 实测全 SLA Goodput | TTFT P95 | TPOT P95 | ITL P99 | 核心优势 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **在线对话 `online_chat` (`C=1,024`)** | **`DP=8 + MTP=2` + 亲和 `skew=6`** | **`10,928.6 tok/s` (`1,366.1/card`) PASS** | `1,410 ms` | `13.56 ms` | `99.7 ms` | 首次单机 8 卡冲破万级全 SLA，较 `MTP=1` (`8,322`) 再涨 **`+31.3%`** |
| **代码代理 `coding_agent` (`C=512`)** | **热态 `DP=8 + MTP=2` / 冷突发 `5P+3D`** | **`8,832.1 tok/s` (`1,104.0/card`) PASS** | `1,419 ms` | `12.45 ms` | `73.0 ms` | 较 `MTP=1` (`5,775`) 暴涨 **`+52.9%`**；冷突发选 PD 将冷启 `ITL P99` 压低 `11.7×` |
| **长文检索 `rag_longctx` (`16K–34K`, `C=256`)** | **`5P+3D DEVICE_URMA + MTP=2` + `skew=12`** | **`3,517.4 tok/s` (`439.7/card`) PASS** | **`3,951 ms`** | **`13.20 ms`** | **`43.1 ms`** | 首次 8 卡通关 RAG `C=256` 全 SLA；较 `DP=8 MTP=2` 原始吞吐 **`+24.0%`**、解码快 **`2.59×`**、尾抖动压低 **`14.1×`** |

## 3. 核心部署要点（一分钟速查）

1. **启用 5 层无损优化栈**（详细环境变量与一键脚本见 [`vllm-ascend@a5/qwen4-35b-a3b: qwen4_a5_opt/README.md`](https://github.com/pbhfcycssjlmm/vllm-ascend/blob/a5/qwen4-35b-a3b/qwen4_a5_opt/README.md)）：
   - `PR #26670 max1024`（动态 TextGR NZ 阈值严格保持 `<= 1024`）+ `weight_nz_mode=2` + `O29A`（融合共享专家门控）+ `O30A`（无损 MTP W8A8 `lm_head`）+ `O27F-A5`（FLA GDN prefill `state_v_first=False`，16K 冷 prefill TTFT P50 `-31.9%` / 输入吞吐 `+40.5%`）。
2. **Engram PLE 放置原则**：8 卡在线服务（`c <= 256`/卡）**务必设 `engram-config '{"cpu_offload":false,"dp_shared_memory":false}'`**（In-HBM 彻底消除 8 进程主机内存争抢）；仅在单波离线超并发洪峰（`c = 320–384`/卡）才切 `cpu_offload:true`。
3. **纯 Rust 零手调自适应网关与统一 `1M` 上下文实证**：推荐统一部署 `open-infer-rsi-lab/router` 的 **`rsi-pd-router` V2.14.2**（Mac `rust-lld` 17s 交叉静态编译 `3.3 MB` ARM64 Linux 二进制，`--routing-policy dual_balanced --enable-dual-ledger-prefix --enable-adaptive-prefill-cost --max-model-len 1048576 --max-body-mb 64 --long-request-token-threshold 65536 --long-request-p-slots 1 --long-request-max-inflight 2 --strip-d-messages`），并按模型原生能力统一开启 **`--max-model-len 1048576`（`1M`）+ `--enable-chunked-prefill`**：
   - **单卡 96 GiB In-HBM `1M` 与超长文实测**：开启 In-HBM Engram（零主机卸载）单卡仍余 **`34.84 GiB` KV（`1,570,964` tokens = `1.50×` 并发 1M）**，`136.5K`（`6.44s` / `5.74ms`）→ `272.9K`（`13.85s` / `5.86ms`）→ `545.7K`（`31.43s` / `6.44ms`）→ **`897K` PD 端到端（`76.04s` / ITL `5.12ms = 195.3 tok/s/u`）** → **`1,027,075` tok (`1M`)（`101.28s`）** 全档 `100%` 捞针 PASS；超限请求网关 `12.4ms`（引擎 `452ms`）返回 `HTTP 400` 防打挂；
   - **`O29A + multistream_overlap_shared_expert=True` 单卡实测**：在含 BF16 `validate_consistency()` 容差修复下，全 `c=1..64` 纯解码稳定提速 **`+1.1%`–`+3.8%`**（`c=1` 不开 `static_kernel` 即达 **`208.8 tok/s/u`**，`c=64` `+3.0%`）；因 Prefill 略增 `+31..105ms`，**在 PD 分离中仅对纯 Decode（`D`）节点开启、Prefill（`P`）保持关闭**；
   - **8 卡 `5P+3D DEVICE_URMA + 1M + rsi-pd-router V2.14.2` 智能座舱 `Auto-Bench 1.0` 全量实测**：6 路 720P 环视图 TTFT 中位仅 **`206.8 ms`**（较 16 卡 A3 快 `4.02×`）、`Auto-T2` 缓存卫生压降 `P95` **`6.76×`**（`1,753→259.2ms`）、`Auto-T5` 思考档 **`200/200 (100%)`**、`Auto-T3` `512K` 混压 `c=32` 短流 `P95` 仅 **`931.4 ms`**（较 A3 低 `11.5×`）、`Auto-B1` 混合流冲至 **`93.85 QPS`（`c=96`, `512/512` 零错，多图 `P95 817.8ms`）**。
4. **按需进阶能力（全部 `opt-in`）**：
   - **纯 P 剪枝增容（`O31-V2`）**：在 `4P+4D` 的 P 节点释放 `6.54 GiB` 显存转 KV；
   - **原生闲时休眠（`--enable-sleep-mode` + `weight_nz_mode=0`）**：单卡释放 `82.81 GiB` HBM（热睡 `0.631s`、唤醒 `1.409s`、`0 MB` 泄漏）；
   - **低并发极限提速（`static_kernel + super_kernel`）**：仅在 `c <= 128` 场景开启（`short_c1` 冲至 `200.9 tok/s/u`，`16k_warm_c128` `+33.0%`）；大批量/8 卡高并发（`c >= 256`）收益归零且多耗 15 分钟冷编，可跳过。
   - **8 卡 `1.084 TiB` Host DRAM L2 二级 KV 卸载与 PD 统一生产栈**：一键执行 `python3 qwen4_a5_opt/apply_all.py --with-l2` 并开启 `VLLM_ASCEND_PINNED_SLAB_PACK=1`（上游 PR `vllm-project/vllm-ascend#27820` `pack_pinned_slabs`，8 卡省 `238–608 GiB`）+ `VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1`（4 桶 `mod 4` 实证将 Turn-2 外部命中由 `24.74%` 提至 **`94.01% = 3.80×`**、R2 墙钟提速 **`3.56×`**；致谢社区先驱 `vllm-project/vllm#58413`）。8 卡 DP `520×26.73K`（`13.90M` tok）达 **`95.77%` 理论上限命中、400.6 GB/s H2D DMA、TTFT P95 `5.11×`**；`5P+3D + MTP=2 + URMA + 694 GiB Slab L2` 统一生产栈 `400×26.73K` 三跳实测 **`4.04×` 墙钟 / `4.24×` TTFT P50 / `4.10×` TTFT P95（`398/400` 零错）**，且 `4P+4D` vs `5P+3D` vs `6P+2D` 三点实证锁定 **`5P+3D`** 为 8 卡 950DT 长上下文 RAG 帕累托最优配比（`Sticky-2C` 路由可另将热点溢出降 `-98.9%`）。
