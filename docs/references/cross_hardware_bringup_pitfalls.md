<!-- SPDX-License-Identifier: Apache-2.0 -->

# 跨硬件推理优化：工具链与实机排雷手册

> 面向 Ascend NPU（Atlas A3 / A5）与 NVIDIA GPU（H800）多硬件推理工程的通用排雷与工具实践；底层硬件物理机理另见 [open-op-wiki](https://github.com/lightnateriver/open-op-wiki)。

## 1. 任务树（Task-Tree）状态管理与跨平台探活
- 结构化任务状态、硬件句柄与中断恢复统一以 `python -m task_tree --root <workspace>/.tasktree <resume|tree|doctor|add|done|checkpoint|handle|claim|push|pop|run|status|ext>` 为单一真源。
- `resume` 输出 `<600` token 防压缩恢复摘要；`doctor` 校验树结构与 OS/lease 活性（`ok=True / errors / warnings`）。
- 长时运行命令统一使用 `tt run <node> --handle-id X --kind experiment --label "..." --lease-minutes 25 -- <cmd>` 自动绑定 OS PID 并在退出时落账 `done/failed`。
- `tt ext` 仅放结构化机读状态卡（自审节律、算力红线、并行就绪与关联任务号胶囊），不塞长篇叙事。
- **Windows 进程探活排雷**：`os.kill(pid, 0)` 在 Windows 等价发送 `CTRL_C_EVENT`（可能误报或中断进程）；须使用纯 stdlib `ctypes` 调用 `OpenProcess(0x1000)` + `GetExitCodeProcess(STILL_ACTIVE=259)` + `CloseHandle`（Win64 句柄声明 `c_void_p` 防截断）。

## 2. 微基准必须绕开前缀缓存（APC）
- 开启 `--enable-prefix-caching` 时，重复相同 prompt 测得的是缓存命中延迟（跨长度平坦假象）而非真实冷 Prefill；每条样本必须在 **prompt 头部**放置唯一前缀，或在组间调用 `/reset_prefix_cache`。
- **多模态特例**：在 `image-first` 负载下循环复用少量图像（如 `frame_idx = i % 8`），图像 token 位于前缀头部导致 APC 命中图像前缀，会**伪装成 ViT 桶预热生效**（造成 A/B 假阴性）。压测须为每条请求构造唯一像素图像（`frame_idx = i`）以彻底绕开 APC。

## 3. NPU 容器单卡映射规范
- Ascend NPU 非默认 Die 的单设备容器映射在启动期易报 `507033 TsdOpen failed`；正确做法为**全设备映射 + `ASCEND_RT_VISIBLE_DEVICES=N`** 精确选卡，多引擎并行时同样统一全设备映射。

## 4. 量化变体按后端严格区分
- Ascend NPU `W4A8_DYNAMIC`（依赖 `quant_model_description.json`，`config.json` 无 `quantization_config`，需显式传 `--quantization ascend`）与 CUDA `FP8`（`config.json` 内置 `quantization_config`，自动识别）互不通用。
- 指向错误权重变体会触发权重加载期 `AttributeError`（缺 `scale_bias` 等）；部署前先核对验证过的引擎启动日志中的真实模型变体与量化参数。

## 5. PD 分离多模态负载顺序与并发饱和度
- **多模态负载顺序（`--mm-payload-order`）**：部分 KV-Connector（如 NVIDIA vLLM `NixlConnector`）在 P 侧执行混合块对齐截断（例如截齐至 `256` token 块边界 `4352 = 17×256`）。若采用 `text-first` 将图像置于超长 prompt 尾部，图像可能落入截断区引发 M-RoPE 尾部负长度 `ValueError` 与引擎级联崩溃；改用 **`--mm-payload-order image-first`**（`[image_url, text]`，已在 `h800_cc_ladder.sh` `h800_5p3d_champion` 默认启用）可将图像固定在头部安全区（`offset ~ 10`），零侵入根治截断崩溃。
- **请求数与并发匹配**：压测时 `requests < concurrency` 会导致严重欠饱和（QPS 可虚跌 `7×`）；应保证 `requests >= 2 × concurrency`、`warmup >= concurrency / 2`（`h800_cc_ladder.sh` 已默认自动派生 `max(64, 2*c)` 与 `max(16, c/2)`）。

## 6. 容器与服务启动排雷
- **Docker 27+ 多卡 `--gpus` 语法**：传多卡设备列表须嵌套 CSV 引号 `--gpus "\"device=0,1,...,7\""`，否则触发 `cannot set both Count and DeviceIDs`。
- **NIXL Side-Channel 端口隔离**：多实例 PD 部署时不仅需错开 HTTP 端口，还必须为每个实例分配唯一 `VLLM_NIXL_SIDE_CHANNEL_PORT` 并配合就绪门禁。
- **彻底清场孤儿进程**：vLLM v1 进程会改名为 `VLLM::EngineCore`，仅 `pkill 'vllm serve'` 可能遗留占满显存的孤儿进程；容器外清场须按 `VLLM::` 精确清理并复核显存归零。
- **真实业务就绪判定**：仅 `/health 200` 不代表模型已完成预热与多模态通路可用，必须以真实业务 `/v1/chat/completions` 返回 `200` 与非空内容作为就绪门禁。

## 7. 投机解码（MTP）跨并发反转与动态降档双门控
- 静态投机解码（如 `MTP=2`）在低并发短序列下吞吐/延迟显著领先（`~1.5×–1.9×`），但在高并发或低接受率多模态场景下会因草稿验证拒绝税导致尾延迟恶化；必须按「场景 × 并发 × 模态」矩阵化选型。
- **动态 MTP 实机双要点**：
  1. `skip_draft_prefill_on_zero=True`（DP=1）可消除 `k=0` 时的草稿 prefill 税，使高并发降档后贴近纯静态 `MTP=0` 零税延迟；
  2. 多模态低并发若需保留投机红利，仅关闭 `disable_on_encoder_active=False` 仍会被第二道门 `mm_ratio_threshold=0.5`（`reason=mm_ratio`）强切 `k=0`，须同步调整 `mm_ratio_threshold > 1.0` 并交由 `batch_tier + min_accept_rate` 精细控档。

## 8. 2K Prefill 广谱派发气泡（负结果排雷）
- 2K Prefill 阶段约 `~198 ms` Host 气泡由数百个 `0.1–1 ms` 碎片化核发射间隙构成，属跨 GDN / QSA / PLE / MoE 的**广谱派发受限**；单一算子融合（如 GDN `fused_qkv_norm`）在此 shape 下实测反慢 `+8.2%`（暖尾确认非 JIT）。广谱派发受限须走 Prefill 图化捕获（ACLGraph / PIECEWISE）而非零散单算子融合。

## 9. 长驻服务与后台进程卫生
- 超过 `20s` 的长任务一律后台执行并配合短轮询/事件回调，避免阻塞交互控制面。
- Windows 下拉起常驻本地 UI/守护服务时，需使用脱离进程树标志（`DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`，`stdin=DEVNULL`、`close_fds=True`、stdout/stderr 重定向至日志文件），防止父进程退出时连带回收常驻服务。
