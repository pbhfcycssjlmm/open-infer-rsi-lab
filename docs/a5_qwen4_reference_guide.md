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
  - 5 层无损优化栈两轮复测：**`2,181.37`**（`+0.83%`）/ **`2,163.05`**（`-0.02%`），逐题 `parsed_match = 94.98% / 95.74%`（门禁 `>= 90%`），首三字一致率 **`86.85% / 86.60%`**（门禁 `>= 80%`）。
- **单卡 & 8 卡节点峰值与实测能效**（连续 1s 8 卡实测功耗采样）：
  - 单卡峰值（`short_c384`）：**`9,439.4 tok/s/die`**（相对同模型 910C 峰值实现 **`10.48×`** 跨代跃升）；
  - 8 卡 `DP=8` 节点峰值（`c=3,072`，`0` 错）：**`71,598.5 tok/s`**（`8,949.8 tok/s/die`，`94.8%` 线性扩展）；稳态功耗 `5,167–5,520 W`，能效峰值 **`13.18M tok/MW`（`0.0759 J/tok`）**。
- **8 卡架构帕累托选型（严格同源：`In-HBM PLE + 前缀亲和 skew=6 + 65K max_model_len`）**：

| 业务场景（Suite 2 全量） | 推荐 8 卡架构 | 实测 SLA Goodput / 吞吐 | TTFT P95 | TPOT P95 | ITL P99 | 对比另一拓扑的核心优势 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **在线对话 `online_chat` (`C=768`)** | **`DP=8` 混合 + 前缀亲和** | **`8,322 tok/s` (`1,040.2/card`) PASS** | `1,243 ms` | `12.16 ms` | `68.5 ms` | 吞吐比 `4P+4D` 高 **`+24.8%`**、TTFT 降 **`-38.0%`** 且全点过 SLA |
| **代码代理 `coding_agent` (`C=384`)** | **热态 `DP=8` / 冷突发 `4P+4D`** | **`5,775 tok/s` (`721.9/card`)** / `5,014 tok/s` (`626.8/card`) 双 PASS | `844 ms` / `1,824 ms` | `11.54 ms` / `13.52 ms` | `39.9 ms` / `40.3 ms` | 热态 `DP=8` 高 **`+15.2%`**；冷启爬坡期 `4P+4D` 将 `ITL P99` 压低 **`11.7×`**（`27.2 vs 319.5 ms`） |
| **长文检索 `rag_longctx` (`16K–34K`, `C=256`)** | **`4P+4D DEVICE_URMA` PD + 前缀亲和** | **`3,722 tok/s` (`465.3/card`)** | `4,501 ms` | **`12.12 ms`** | **`34.3 ms`** | 原始吞吐反超 `DP=8` **`+4.4%`**，解码快 **`2.41×`**，尾抖动压降 **`16.9×`**（`34.3 vs 580.0 ms`） |

## 3. 核心部署要点（一分钟速查）

1. **启用 5 层无损优化栈**（详细环境变量与一键脚本见 [`vllm-ascend@a5/qwen4-35b-a3b: qwen4_a5_opt/README.md`](https://github.com/pbhfcycssjlmm/vllm-ascend/blob/a5/qwen4-35b-a3b/qwen4_a5_opt/README.md)）：
   - `PR #26670 max1024`（动态 TextGR NZ 阈值严格保持 `<= 1024`）+ `weight_nz_mode=2` + `O29A`（融合共享专家门控）+ `O30A`（无损 MTP W8A8 `lm_head`）+ `O27F-A5`（FLA GDN prefill `state_v_first=False`，16K 冷 prefill TTFT P50 `-31.9%` / 输入吞吐 `+40.5%`）。
2. **Engram PLE 放置原则**：8 卡在线服务（`c <= 256`/卡）**务必设 `engram-config '{"cpu_offload":false,"dp_shared_memory":false}'`**（In-HBM 彻底消除 8 进程主机内存争抢）；仅在单波离线超并发洪峰（`c = 320–384`/卡）才切 `cpu_offload:true`。
3. **前缀亲和路由与上下文长度**：无论 `DP=8` 还是 `4P+4D DEVICE_URMA` PD，务必搭配有界偏斜前缀亲和代理（`max_skew=6`，`a5_prefix_dp_proxy.py` / `a5_prefix_pd_proxy.py`）并设 `--max-model-len 65536`（避免真实 34K RAG 请求触发 HTTP 400）。
4. **按需进阶能力（全部 `opt-in`）**：
   - **纯 P 剪枝增容（`O31-V2`）**：在 `4P+4D` 的 P 节点释放 `6.54 GiB` 显存转 KV；
   - **原生闲时休眠（`--enable-sleep-mode` + `weight_nz_mode=0`）**：单卡释放 `82.81 GiB` HBM（热睡 `0.631s`、唤醒 `1.409s`、`0 MB` 泄漏）；
   - **低并发极限提速（`static_kernel + super_kernel`）**：仅在 `c <= 128` 场景开启（`short_c1` 冲至 `200.9 tok/s/u`，`16k_warm_c128` `+33.0%`）；大批量/8 卡高并发（`c >= 256`）收益归零且多耗 15 分钟冷编，可跳过。
   - **8 卡 `1.084 TiB` Host DRAM L2 二级 KV 卸载**：一键执行 `python3 qwen4_a5_opt/apply_all.py --with-l2` 并开启 `VLLM_ASCEND_PINNED_SLAB_PACK=1`（消除 `torch_npu` pow2 锁页膨胀，8 卡省 `238–608 GiB`）+ `VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1`（修复 `bpc=4` 下 75% 长度 Turn-1 Mamba 丢弃 Bug）。在 8 卡 `520×26.73K`（`13.90M` tok，超 HBM `1.79×`，纯 HBM 命中 `0.0%`）实测：**外部前缀命中 `95.77%`（触达理论天花板 `25,600/26,732`）**、8 卡聚合回载 DMA **`400.6 GB/s`**（`298.35 GB` 存取）、R2 墙钟 **`-42.5%`**（`81.52 → 46.88s`）、TTFT P50 **`-61.2%`**（`3,682 → 1,427ms`）、**TTFT P95 `-80.4%`（`8,948 → 1,753ms`, `5.11×`）**，`519/520` 无损零错。
