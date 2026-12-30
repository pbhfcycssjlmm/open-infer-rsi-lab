# Router & Gateway Workspace (`router/` — 填空 + 自研区)

本干净分支（`arena/clean-slate-ecosystem`）已移除历史预研/私有路由实现，仅保留本空白占位目录。

## 推荐起点与自研规范

1. **零依赖通用基线代理**：直接复用已注册且已埋点的标准库多副本代理 [`infer_rsi/ops/starter_rr_proxy.py`](../infer_rsi/ops/starter_rr_proxy.py)（内置 `backlog=1024`、非阻塞 `read1()` SSE 流式转发与 JSON `{}` 体的 `/reset_prefix_cache` 扇出）：
   ```bash
   python3 -m infer_rsi.ops.starter_rr_proxy \
     --host 127.0.0.1 --port 18000 \
     --backend-base-port 18100 --num-backends 8 --backlog 1024
   ```
2. **按需在此自研 / 扩展**：
   - 如实测确认前端代理或热点前缀调度成为瓶颈（先用 `prefill_capacity_model` 与 `online_npu_profile_diagnose` 验真，注意单进程 Python 代理 `~80–100 req/s` 上限及 `hotspot_set_gib <= die_kv_gib` 拐点），可在本目录实现多进程异步 / Rust / Go 路由，并通过 `launch_lint` 静态门禁检查。
   - 任何新发现的代理/路由物理边界，请同步反哺至 `open-op-wiki/wiki/system/negative-registry.md` 与 `cases/`。
