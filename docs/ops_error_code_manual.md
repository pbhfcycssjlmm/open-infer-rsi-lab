

<!-- BEGIN_AUTO_GENERATED_ERROR_CATALOG -->
> 以下索引表由 [`infer_rsi/data/error_code_catalog.json`](../infer_rsi/data/error_code_catalog.json) 通过 `python3 -m devtools docs-sync` 自动生成，严禁手工改写本区块。

<a id="infer-rsi-e001"></a>
### `INFER-RSI-E001`：GatherV3Base / aclnnChunkGatedDeltaRuleFwd 507035 异步竞态崩
- **日志特征**：`[INFER-RSI-CODE:E001]`、`gather_v3_base.h:137`、`error code is 507035`、`BRIDGE_GUARD_REQUIRED_NO_NATIVE_MARKER`。
- **物理根因**：Chunked-Prefill + 投机解码（`MTP/DMTP`）`c >= 4` 混合步中，旧镜像单槽 CPU staging buffer 在异步 H2D 完成前被下一步覆写导致索引越界。
- **修复与放行**：导出 `VLLM_ASCEND_QWEN4_GDN_INDEX_RACE_FIX=1`（开启任意 Qwen4 优化时运行时伴随护栏已自动补齐并打印 `[INFER-RSI-BEACON:E001-GUARD-ON]`）；换新镜像后以指纹漂移与 `#25863` 核验确认是否原生免疫。
- **一键复验**：`python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode dmtp --max-num-seqs 12 --max-model-len 65536 --max-num-batched-tokens 2048`

<a id="infer-rsi-e002"></a>
### `INFER-RSI-E002`：单机投机解码 `--max-num-batched-tokens > 2048` 引发静默 `early_eos` 截断
- **日志特征**：`[INFER-RSI-CODE:E002]`、`STANDALONE_BATCHED_TOKENS_EARLY_EOS_RISK`，或 `c >= 4` 评测 `mean_out` 异常腰斩（如 `720 -> 297`）但无报错。
- **物理根因**：单机 Chunked-Prefill + 投机解码批预算过大时，混合步校验出现异常早停；改为 `2048` 后实测 `mean_out` 恢复 `713–720` 且吞吐反涨 `+51.7%`。
- **修复与放行**：单机投机解码硬锁 `--max-num-batched-tokens 2048`，且所有评测表强制打印 `mean_out` 复核。
- **一键复验**：`python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode dmtp --max-num-seqs 12 --max-num-batched-tokens 2048`

<a id="infer-rsi-e003"></a>
### `INFER-RSI-E003`：DMTP 缺失 `SWA_MERGE` 或关闭 Chunked-Prefill 引发 KV 显存断崖缩水
- **日志特征**：`[INFER-RSI-CODE:E003]`、`MISSING_SWA_MERGE`、`ACTIVATION_HBM_TAX_RISK`，或可用 KV 暴跌至 `~38K`（`6.94×` 缩水）/ 少 `10–12 GiB`。
- **物理根因**：① 关 `VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS=1` 将 5 层 SWA 草稿拆成独立分配组；② `--no-enable-chunked-prefill` 把 `max_num_batched_tokens` 拉至 `65536` 在 `profile_run()` 永久吃掉 `10.2–11.8 GiB` 激活显存。
- **修复与放行**：DMTP `>32K` 必开 `VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS=1`；保持 chunked-prefill（PD 用 `8192`，单机投机用 `2048`）；`>=128K` 长上下文池硬切非 DMTP Crown（`1.14M KV/die`）。
- **一键复验**：`python3 tools/mm_bench/auto_rsi_pipeline.py context-budget --spec-mode dmtp --tp-size 1 --max-model-len 65536 --concurrency 4`

<a id="infer-rsi-e004"></a>
### `INFER-RSI-E004`：PD 分离 Mooncake 路径与 `DFLASH_FA3=1` 冲突（`0x2a`）
- **日志特征**：`[INFER-RSI-CODE:E004]`、`PD_DMTP_FA3_CLASH`、`LightningIndexerV2Metadata errorCode=0x2a`。
- **物理根因**：`fa3_backend.py` 的自定义 AICPU 调度器与 `MooncakeConnectorV2` ADXL 直连冲突（2×2 隔离已实证单机可安全开 `FA3=1`，PD 必关）。
- **修复与放行**：PD 分离部署硬设 `VLLM_ASCEND_DMTP_DFLASH_FA3=0`（且生产高并发 PD 主力直接选用非 DMTP Crown V22/V23.1，SLA 吞吐领先 `2.9×`）。
- **一键复验**：`python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode dmtp --pd-mode`

<a id="infer-rsi-e005"></a>
### `INFER-RSI-E005`：CANN `ACLNN_CACHE_LIMIT` 默认无界引发宿主机 C++ 堆慢漏 OOM
- **日志特征**：`[INFER-RSI-CODE:E005]`、`UNBOUNDED_ACLNN_CACHE_RSS_RISK`，或 `InferSoak-Guard` 报 `TTE_BREACH`（`host_rss_mb` `+827 MB/h` 而 `NPU HBM/KV/FD` 全归零）。
- **物理根因**：CANN `libnnopbase.so` 默认每进程缓存 `10,000` 个 C++ `aclOpExecutor` 对象（Python 堆仅占 `<1.4%`），在 Prefill 动态 shape 下持续推高宿主机 RSS。
- **修复与放行**：必设 `ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072`（`run_pd.sh` 非 stock 已默认生效）：3 臂实机标定甜蜜点 `2048` 较 `10000` 消除动态长度 Prefill RSS 爬升（`-9.8 MB` vs `+188.9 MB/300req`）且 `C=8` TTFT `-24.2%`，较 `512` 消除 chunked-prefill 溢出抖动（`C=8` TPOT `-49.3%`、300 变长总耗时 `-8.1%`）；Decode 侧 `1.35 KB/req` 残余来自 Mooncake C++ 传输堆，靠 `MALLOC_TRIM_THRESHOLD_` 抑制且 `TTE > 427h`。
- **一键复验**：`ACLNN_CACHE_LIMIT=2048 python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode mtp --max-num-seqs 12 --max-num-batched-tokens 2048`

<a id="infer-rsi-e006"></a>
### `INFER-RSI-E006`：高并发掉出 ACLGraph 捕获桶引发 `2.6×–2.9×` 性能断崖
- **日志特征**：`[INFER-RSI-CODE:E006]`、`CUDAGRAPH_CAPTURE_UNDER_CONCURRENCY`，或 `c=12` 吞吐腰斩 / SQLite `npu_busy < 85%`。
- **物理根因**：`decode_cudagraph_capture_request_sizes` 上限低于目标并发（如 `[1,2,4,8]` 漏含 `12`），或旧镜像触发 `vllm#75580` (`TODO(#59537)`) DFlash 捕获截断。
- **修复与放行**：将 `decode_cudagraph_capture_request_sizes` 扩至覆盖峰值并发（如 `[1,2,4,8,12,16]`），启动前通过 `safety-guard --capture-sizes` 与运行时 `[INFER-RSI-CODE:E006]` 埋点双重守门。
- **一键复验**：`python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode dmtp --capture-sizes 1,2,4,8,12,16 --eval-concurrencies 1,4,8,12 --max-num-batched-tokens 2048`

<a id="infer-rsi-e007"></a>
### `INFER-RSI-E007`：开源 `Piggy12` 草稿在异构混合步 `c >= 4` 触发 `aivec error 0x10 / 507035`
- **日志特征**：`aivec error ... error code=0x10`、`507035`（Driver `26.1.3 / CANN 9.3.0.P253` 下无论 `FA3=0/1` 均在 `c>=4` 复现 `115/120/120` 失败）。
- **物理根因**：单变量已排除 `FA3` 与 `GDN_INDEX_RACE_FIX` 缺失；聚焦 `Piggy12` 独有 `use_hc + 4SWA+1full_attn + mrope + head_dim=256` 混合步路径与 `Driver 26.1.3` 交互（同机自研全 SWA 草稿与原生 `MTP=1` 全零错）。
- **修复与放行**：生产避开 `Piggy12` `c >= 4` 混合步，按四档配方改用自研全 SWA 草稿（多模态/单流）或原生 `MTP=1` / Crown V22/V23.1（通用高并发/长上下文）；如需根治请开 `ASCEND_LAUNCH_BLOCKING=1` 抓精确同步栈。
- **一键复验**：`python3 tools/mm_bench/eval_specbench_tier_c.py --help`

<a id="infer-rsi-e008"></a>
### `INFER-RSI-E008`：环境/代码指纹漂移（`FINGERPRINT_DRIFT`，退出码 `3`）
- **日志特征**：`[INFER-RSI-CODE:E008][FINGERPRINT-DRIFT]`、`SIGNATURE_CHANGED_AGENT_REVIEW_REQUIRED`。
- **物理根因**：基础镜像（vLLM / vLLM-Ascend / CANN / HDK Driver）、上游被 Hook 源码文件或本地补丁相对基线锁文件发生了 SHA-256 变更。
- **修复与放行**：严禁盲跑或跨版本混算基准；逐条执行行动卡中的 `Run:` 命令复核并验证零卡单测，确认无误后执行 `auto_rsi_pipeline.py fingerprint --write-lock <lock.json>` 刷新研发锁（客户冻结包严禁覆写 `RELEASE_FINGERPRINT_SEAL.json`）。
- **一键复验**：`python3 tools/mm_bench/auto_rsi_pipeline.py fingerprint --check-lock RELEASE_FINGERPRINT_SEAL.json`

<a id="infer-rsi-e009"></a>
### `INFER-RSI-E009`：混合 Mamba/GDN 开启 Prefix Cache 时 `--max-num-batched-tokens` 遭块对齐静默截断
- **日志特征**：`INFER-RSI-E009`、`clips non-final prefill chunks to multiples of block_size`、或开启 Hybrid APC 后冷请求 TTFT 异常暴涨 ~1.9×。
- **物理根因**：`Scheduler._mamba_block_aligned_split` 将非末尾 prefill chunk 向下取整至 `mamba_block_size` 整数倍（如 `1152`）；常规 `--max-num-batched-tokens 2048` 被截断为 `1152`（每步静默浪费 `43.8%` 预算），实测冷首字延迟从 `1,967 ms` 恶化至 `3,725 ms`（`1.89×`）。
- **修复与放行**：开启混合模型 `--enable-prefix-caching` 时将 `--max-num-batched-tokens` 设为 `mamba_block_size` 整数倍（如 `2304=2×1152` 或 `4608=4×1152`）：实测 `2304` 冷首字恢复 `1,882 ms`（`-49.5%`，`0.96×` 零冷税）且热命中提速 `6.72×`（上游 PR `vllm-project/vllm#75822`）。
- **一键复验**：`python3 -m infer_rsi advise doctor --enable-prefix-caching --mamba-block-size 1152 --max-num-batched-tokens 2304`

<a id="infer-rsi-e010"></a>
### `INFER-RSI-E010`：`vLLM 0.35.0+` Mooncake PD `HND -> BLNHC` 布局回落导致 TP=1 多 KV-Head 启动崩
- **日志特征**：`INFER-RSI-E010`、`KV connector cache layout HND does not satisfy every supported set; valid layouts: ['BLNHC', 'BLHNC']`、`MooncakeConnector NHD requires exactly one KV head per TP rank`。
- **物理根因**：`vLLM 0.35.0` 中 `MooncakeConnector` 返回旧别名 `HND`（解析为 `LBHNC`），当模型仅支持块外层布局 `['BLNHC', 'BLHNC']` 时回落为 `BLNHC`（NHD），触发 GQA `num_kv_heads=2`（`TP=1`）在 `register_kv_caches` 崩溃（上游 `vllm#59594`）。
- **修复与放行**：在 `vLLM 0.35.0+` Mooncake PD 的 Prefill 与 Decode 两侧显式导出 `VLLM_KV_CACHE_LAYOUT=BLHNC`（实测 `O4B/O4C/O5` 一次跑通，且 P+D 双端 Hybrid APC 削减 Mooncake RDMA 流量 `-81.4%`、2×全量 MME `2198.46/2198.20` 无损通过）。
- **一键复验**：`VLLM_KV_CACHE_LAYOUT=BLHNC python3 -m infer_rsi advise doctor --is-pd --enable-prefix-caching --max-num-batched-tokens 4608`

<a id="infer-rsi-e011"></a>
### `INFER-RSI-E011`：危险运维指令（`pkill -9` 驱动级 52GB HBM 泄漏 / `fuser` 共享 SFS D-state / 双 Die 整卡复位）
- **日志特征**：`INFER-RSI-E011`、脚本含 `pkill -9` / `kill -9`、`fuser` 或 `npu-smi set -t reset`。
- **物理根因**：实机验证（HDK `26.1.3`）表明对 `vllm serve` 使用 `pkill -9` 会在驱动层遗留约 `52 GB` 不可回收 HBM（仅重启宿主机恢复）；在挂载共享 SFS 的宿主机执行 `fuser` 易陷入不可中断 `D`-state；双 Die Atlas A3 整卡复位会误杀同卡邻 Die 业务。
- **修复与放行**：一律使用优雅退出 `pkill -TERM` / `docker stop`；用 `/proc/*/fd` 或 `docker inspect` 替代 `fuser`；严禁对共享双 Die 卡执行 `npu-smi set -t reset`。
- **一键复验**：`python3 -m infer_rsi verify selftest --domain ops`

<a id="infer-rsi-e012"></a>
### `INFER-RSI-E012`：`enable_npugraph_ex + enable_static_kernel` 在 `capture_model()` 结束后未冻结导致生产态 35s 停顿
- **日志特征**：`INFER-RSI-E012`、服务就绪后日志出现 `[op_compiler] static kernel compile start`、`Avg generation throughput: 0.0 tokens/s`、Suite 2 单档 `TTFT P95` 突增至 `34–36s`。
- **物理根因**：`npugraph_ex` 在 `capture_model()` 结束后仍保持 `AclGraph.config['static_kernel_compile']=True`；当线上混合 batch 走 eager 路径命中 `sym_range` 内（例如从 draft-decode 混入的 `4/8/16/32/64`）未捕获 shape 时，会在 EngineCore 业务线程同步调用 `op_compiler` 冻结 `32–36s`。
- **修复与放行**：在 `NPUWorker.compile_or_warm_up_model()` 完成 `capture_model()` 后调用 `freeze_static_kernel_compilation()` 解除已编译/缓存图上的运行期静态核编译武装，且多 Decode 场景采用每 Decode 独立容器隔离 `/workspace/static_kernel_install`。
- **一键复验**：`python3 -m infer_rsi verify selftest --domain ops`

<a id="infer-rsi-e013"></a>
### `INFER-RSI-E013`：Qwen4 开启 `enable_thinking=true` 但未配 `--reasoning-parser` 导致 `</think>` 被静默删除、答案与思考链粘连
- **日志特征**：`INFER-RSI-E013`、`avg_reasoning_chars=0.0`、`content` 出现无分隔符粘连（如 `...as requested.Yes`）且 MME 评测 `unparsed_responses` 暴增、Cognition 异常坍塌。
- **物理根因**：在 Qwen4 的 `tokenizer_config.json` 中 `<think>` (`248068`) 与 `</think>` (`248069`) 被标记为 `special: true`；当 `vllm serve` 未启用 `--reasoning-parser` 时，OpenAI 接口默认 `skip_special_tokens=True` 会静默剥离 `</think>`，将思考过程与最终答案直接拼接为同一字符串。
- **修复与放行**：在 Prefill 与 Decode 两侧启动参数显式启用 `--reasoning-parser qwen3`（`ParserEngine.adjust_request()` 自动置 `skip_special_tokens=False` 并将思考链拆入 `message.reasoning`，将纯净答案保留在 `message.content`）；客户端需同时兼容 `message.reasoning`（vLLM 0.35+）与 `message.reasoning_content`（vLLM 0.34）。
- **一键复验**：`python3 -m infer_rsi verify selftest --domain ops`

<a id="infer-rsi-e014"></a>
### `INFER-RSI-E014`：Atlas A3 TP=1 `SuperKernel` 场景误开 `multistream_overlap_shared_expert` 导致吞吐大幅回退（非 `npugraph_ex` 新底座除外）
- **日志特征**：`INFER-RSI-E014`、`multistream_overlap_shared_expert=True` 且处于旧 `npugraph_ex + SuperKernel/static_kernel`（`TP=1`）、NPU Profile 核数激增 `+14,214`。
- **物理根因**：在旧 `npugraph_ex`（`TP=1` + `enable_static_kernel/enable_super_kernel=True`）下开启 `multistream_overlap_shared_expert` 会在 41 层 MoE 的 `SuperKernel` 边界内插入跨流同步事件，切碎融合（910C 实测 `c=1 -10.3%`、`c=64 -4.6%`）；而在去 `npugraph_ex` 新底座（`enable_npugraph_ex=False`）下无 `SuperKernel` 可碎，开启后反获 `-0.68 ms`（`15.25→14.57 ms`）正收益。
- **修复与放行**：旧 `SuperKernel` 生产栈显式保持 `"multistream_overlap_shared_expert": false`；或切换至下一代 `enable_npugraph_ex=false` 底座后再开启 `O32` 释放共享专家重叠收益。
- **一键复验**：`python3 -m unittest tests/test_cloud_differentiation_and_oracles.py`

<a id="infer-rsi-e015"></a>
### `INFER-RSI-E015`：多轮 Agent 客户端改写或删除历史消息导致混合 SSM 前缀缓存失效与 TTFT 飙升
- **日志特征**：`INFER-RSI-E015`、多轮对话中 APC 命中率异常偏低、同一会话前后轮 `messages[0..k]` 发生改写或删减。
- **物理根因**：客户端在 `system` 提示词中注入动态时间戳/ID、工具定义序列化顺序抖动、或在后续轮次删除/改写历史消息（如临时纠错 note 或旧工具输出），导致最长公共前缀断裂并在混合 GDN/QSA `block_size=640` 周期快照下触发大段重算。
- **修复与放行**：保持客户端历史消息严格追加式（append-only）：冻结 `system` 提示词与工具定义顺序，动态信息与纠错说明统一追加至尾部新消息，并使用 `audit_agent_harness_history()` 离线体检多轮日志。
- **一键复验**：`python3 -m unittest tests/test_cloud_differentiation_and_oracles.py`

<a id="infer-rsi-e016"></a>
### `INFER-RSI-E016`：PD 分离流式 Function Calling 仅单侧启用 `--tool-call-parser` 导致 HTTP 400 失败
- **日志特征**：`INFER-RSI-E016`、`"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`、PD 集群仅 Prefill 或仅 Decode 挂工具调用解析器。
- **物理根因**：在 PD 分离流式 Function Calling 链路中，携带 `tool_choice: auto` 的请求会依次经过 Prefill（产出首 token 与首块 `delta.tool_calls`）和 Decode（续生成后续参数片段）；两侧 OpenAI Server 均对入参做严格校验且 Decode 需持续解析 `tool_calls`，任一侧缺参数即返回 HTTP 400。
- **修复与放行**：在 Prefill 与 Decode 两侧对称传入完全一致的 `--enable-auto-tool-choice --tool-call-parser <parser>`，严禁在 PD 代理侧对 Decode 剥离 `tool_choice`。
- **一键复验**：`python3 -m unittest tests/test_cloud_differentiation_and_oracles.py`

<!-- END_AUTO_GENERATED_ERROR_CATALOG -->
