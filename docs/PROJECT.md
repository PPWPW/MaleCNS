# 正式项目说明

## 项目目标与当前范围

本项目的目标是实现“真实果蝇连接组（MaleCNS v1.0）约束循环神经网络学习魔方距离估值 → 有预算双向加权 A* 搜索生成复原序列 → 本地三维交互网页演示”的端到端闭环。用户可手动转动或执行任意步数随机打乱（如 20 步、100 步、1,000 步乃至 5,000 步），提交当前状态由本地连接组模型引导搜索求解，并实时查看搜索进度与三维复原动画（支持经典魔方视图与具身果蝇神经元实时脉冲视图）。

当前默认交付采用 **4,096 节点、396,317 条有向真实连接、512 输入/输出端口、3,171,870 可训练参数** 的 `models/malecns-cube-xl.pt` 模型（同时保留 2,048 节点 `models/malecns-cube-large.pt` 与 256 节点 `models/malecns-cube.pt` 供随时切换或低资源回退）。网络固定原始连接拓扑与递质符号，仅学习已有连接幅值缩放、节点偏置、时间更新系数及输入/输出适配层。模型只输出状态到复原态的标量距离估值，复原动作序列完全由该网络引导的标准搜索算法生成，不调用任何传统魔方求解器或模式数据库。

XL 宽端口模型在 **48 个隔离开发状态（10～1,000 步）** 上取得 **48/48（100.0%）** 复原率，在 **80 个独立验收状态（覆盖 10、14、20、25、30、100、1,000、5,000 步各 10 例）** 上取得 **80/80（100.0%）** 复原率（中位耗时 **5.60 秒**、平均解长 **30.45 步**，全部通过回放复原校验）。详见 [4096 节点模型报告](XL_MODEL.md) 与 [2048 节点扩容说明](LARGE_MODEL.md)。

---

## 模块架构与数据流

整套代码采用清晰的本科课程级经典方法，无冗余黑盒模块：

| 模块 | 文件 | 职责 |
|---|---|---|
| 魔方环境 | `src/malecns_cube/cube.py` | 54 色块状态、18 种面转动置换（HTM）、后继枚举与复原判定 |
| 连接组图与诊断 | `graph.py`、`diagnostics.py`、`controls.py`、`download.py` | 官方数据下载、真实诱导子图构建、强连通与端口可达性审计、保度重连对照 |
| 估值网络与扩容 | `models.py`、`expand_model.py` | 324 维独热输入、真实连接掩码循环动力学、矩阵缓存与 FP16 加速、跨节点与跨端口无损扩容 |
| 训练框架 | `train.py`、`value_iteration.py` | 精确浅层 BFS 监督预训练、带浅层锚点的标准单步 Bellman 拟合价值迭代（支持 AMP 与余弦退火） |
| 搜索引擎 | `search.py`、`bidirectional_search.py` | 批量加权 A* 单向搜索、基于置换群左平移不变性与同面剪枝的批量双向加权 A* 搜索 |
| 验证与验收 | `search_validation.py`、`evaluate_search.py`、`xl_development.py` | 严格父状态与 18 后继隔离的搜索验证集构建、候选配对筛选与多深度独立验收 |
| 在线服务与可视化 | `app.py`、`project.py`、`anatomy.py`、`visualize.py`、`visualizer.html`、`embodied.html`、`cli.py` | 本地环回 HTTP 服务、可取消异步工作线程、经典三维魔方与具身果蝇 141k 神经元实时脉冲双视图、离线播放器与便携权重导出 |

**在线推理流程**：浏览器记录从复原态出发执行的合法动作序列 → 本地服务重建当前 54 色块魔方状态（动作历史仅用于状态重建，绝不用于逆序作弊求解） → 连接组网络批量估值与双向加权 A* 搜索 → 校验所得解确能复原后返回 → 页面自动播放动画。服务启动时仅加载一次独立推理权重，无需读取约 1.1 GB 原始连接组文件。

---

## 启动与运行方式

### 1. 一键启动默认交互服务

Windows 可直接双击根目录 `start.cmd` 或在终端执行：

```powershell
.\start.cmd
# 启动具身果蝇 + 141k 神经元脉冲视图：
.\start.cmd --view embodied
```

跨平台（Windows / Linux / macOS）可使用统一 Python CLI 启动：

```bash
python -m malecns_cube app --device auto --port 8765
```

服务默认监听 `http://127.0.0.1:8765` 并自动打开浏览器，按 `Ctrl+C` 停止。未传 `--checkpoint` 时按以下顺序自动查找真实 MaleCNS 模型：
1. `models/malecns-cube-xl.pt`（4,096 节点 / 512 端口，默认双向搜索、60 秒、200,000 次扩展、权重 15.0、批量 128）
2. `models/malecns-cube-large.pt`（2,048 节点，默认单向搜索、15 秒、100,000 次扩展、权重 5.0、批量 32）
3. `models/malecns-cube.pt`（256 节点，默认单向搜索、15 秒、20,000 次扩展、权重 1.5、批量 1）
4. `runs/` 下保留的历史真实图检查点。

### 2. 指定模型、设备或端口启动

```bash
python -m malecns_cube app --checkpoint models/malecns-cube-large.pt --device cuda --port 8765
python -m malecns_cube app --checkpoint models/malecns-cube-xl.pt --device cpu --port 8766 --no-open
```

---

## 页面操作与课堂演示建议

1. **确认模型状态**：打开页面后查看“MaleCNS 求解”面板，核对已加载的节点数（`4,096`）、连接数（`396,317`）、参数量（`3,171,870`）、搜索策略（`双向搜索 · 批量 128`）及推理设备（`CUDA` / `CPU`）。
2. **任意步数打乱或手动旋转**：点击“随机打乱”（默认 12 步，可在 **1～5,000 步** 间自由输入，如 30 步、100 步、1,000 步或 5,000 步；大于 30 步时自动瞬时应用状态，无需等待漫长打乱动画），或使用右侧面旋转按钮 / 键盘 `U R F D L B`（配合 `Shift` 逆转）手动打乱。
3. **在线求解与预算调节**：可按需调整**最长搜索时间（0.1～60 秒）**、**最多搜索状态数（1～300,000）** 与 **启发式权重（0～25，XL 默认 15.0）**，点击“求解当前状态”。求解期间实时刷新已扩展/生成状态数与秒数，支持随时点击“取消搜索”。
4. **动画回放与存档**：求解成功后自动播放复原过程（约 25～35 步），支持暂停、上一步/下一步、重播、点击时间线任意动作节点跳转，以及通过“导出回放 ↓” / “导入 JSON”保存和复现完整演示案例。

---

## 模型导出与跨设备交付

训练得到经过验证的检查点后，导出便携式独立推理权重与同名 JSON 模型卡：

```bash
python -m malecns_cube export-model --checkpoint runs/xl-wide-value/best.pt --output models/malecns-cube-xl.pt --force
```

在另一台计算机上运行推理服务，只需保留 `src/`、`models/`、`start.cmd`、`pyproject.toml` 与文档（无需拷贝 `data/raw/` 或 `runs/`），并在 Python 3.11+ 环境中安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
python -m malecns_cube doctor
.\start.cmd
```

`start.cmd` 依次查找环境变量 `MALECNS_PYTHON`、项目内独立虚拟环境 `.venv`（支持 Conda `-p .\.venv` 与标准 `venv`）以及系统 `PATH` 中的 `python`，不会依赖或修改任何外部其他项目的环境。

---

## 常见问题排查

| 现象 | 解决方法 |
|---|---|
| 提示找不到真实模型 | 确认已执行 `git lfs pull` 且 `models/malecns-cube-xl.pt` 存在，或通过 `--checkpoint` 指定真实图模型 |
| 缺少 `torch` / `numpy` | 运行 `python -m malecns_cube doctor` 检查当前解释器路径，安装依赖或设置环境变量 `MALECNS_PYTHON` |
| CUDA 不可用 | 改用 `--device cpu`（建议适当下调最大扩展数或等待更长时间），或在当前环境中安装带 CUDA 支持的 PyTorch |
| 端口 8765 被占用 | 停止已有服务终端，或通过 `--port 8766` 更换端口 |
| 个别极端状态预算耗尽 | 将最长搜索时间调至 60 秒、最大搜索状态数调至 300,000，或微调启发式权重（如 12～18）后重试 |

原始连接组数据遵循 [MaleCNS 官方 CC-BY-4.0 许可](https://male-cns.janelia.org/download/)，分发模型与代码时请保留原始数据出处署名。文献综述见 [魔方机器学习调研](RUBIK_ML_RESEARCH.md)。
