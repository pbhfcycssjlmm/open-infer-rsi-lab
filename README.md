# Open Infer RSI Lab

**构建高质量大模型推理云服务，建设自动优化工程体系。**

本仓库面向人类读者与 AI Agent 提供精简的三大核心入口——请按需直接阅读：

| 核心入口 | 面向受众 | 内容摘要 |
| :--- | :--- | :--- |
| **1. [Agent 配置与部署指南](docs/agent_setup_guide.md)**<br/>*(配套：[仓库与证据索引](docs/series/repo-and-evidence-index.html))* | **AI Agent / 开发者** | 仓库 Fork、硬件与环境自动探测、模型部署、CC-Bench 压测、33 源前沿情报与在线控制台的完整执行手册。 |
| **2. [《初心、成绩与未来计划》](docs/series/index.html)** | **决策者 / 工程师 / 社区** | 商业目标与演进历程、Atlas A5 / Atlas A3 / NVIDIA H800 三平台同源实测成绩、CC-Bench v2 综合评分堆叠图、上游开源 PR 与未来计划。 |
| **3. [《技术演进架构与研发价值观》](docs/series/architecture-and-values.html)** | **架构师 / 技术同行** | 前沿信息源筛选标准、核心开源仓库分工、自动优化工程体系与防腐化治理实践。 |

---

## 给 AI Agent 的一句话启动指令

将本仓库地址 `https://github.com/pbhfcycssjlmm/open-infer-rsi-lab` 发送给您的 AI Agent，并提示：

> **“请先阅读 `docs/agent_setup_guide.md`，按其中流程引导我完成仓库初始化、环境探测、推理服务部署与基准评测。”**

---

## 核心公开仓库

- **控制面与评测底座（本仓）**：[`pbhfcycssjlmm/open-infer-rsi-lab`](https://github.com/pbhfcycssjlmm/open-infer-rsi-lab)
- **异构硬件机理与排障知识库**：[`lightnateriver/open-op-wiki`](https://github.com/lightnateriver/open-op-wiki)
- **统一昇腾优化分支（`feat/qwen4-35b-a3b`）**：[`pbhfcycssjlmm/vllm-ascend`](https://github.com/pbhfcycssjlmm/vllm-ascend)

> 本地离线预览《初心》与《架构》HTML：`python3 -m http.server 18765 --directory docs`，浏览器访问 `http://127.0.0.1:18765/series/index.html`。
