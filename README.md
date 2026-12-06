# MaleCNS Cube

《机器学习实践》课程项目：基于果蝇真实连接组（MaleCNS v1.0）构建拓扑与递质符号约束的循环神经网络，学习三阶魔方到复原态的面转动距离（HTM）估值，再结合标准批量双向加权 A* 搜索自动生成复原动作序列，并通过本地三维交互网页实时演示任意步数打乱、在线求解、进度监控与动画回放。

当前默认部署模型为 **`models/malecns-cube-xl.pt`**：采用 MaleCNS v1.0 的 **4,096 节点、396,317 条真实有向连接子图**，配备 **512 个输入端口、512 个输出端口与 2,048 维适配隐藏层，共 3,171,870 个可训练参数**（内部连接拓扑与递质符号严格固定，仅训练真实边幅值缩放、节点偏置、时间更新系数及输入/输出适配层）。该模型完全使用**浅层精确 BFS 监督 + 标准单步 Bellman 拟合价值迭代（FP16 混合精度 + 余弦退火学习率）+ 批量双向加权 A* 搜索**，无任何繁琐的自定义复杂算法；在涵盖 **10、14、20、25、30、100、1,000、5,000 步共 80 个独立任意打乱状态** 的正式验收中取得 **80/80（100.0%）** 全复原（中位耗时 **5.60 秒**、平均耗时 **7.70 秒**、平均解长 **30.45 步**，全部通过逐动作回放校验），同时精确浅层测试集 MAE 降至 **0.2603**。原有 2,048 节点模型 `models/malecns-cube-large.pt` 与 256 节点模型 `models/malecns-cube.pt` 完整保留作为轻量回退。

> 模型只提供学习的启发式距离估值，搜索全程不调用传统魔方求解器（如 Kociemba）或模式数据库（PDB）；加权启发式搜索旨在规定预算内快速找到合法复原路径，不保证路径最短。

---

## 环境要求与安装配置

### 1. 软硬件环境要求

本项目仅依赖 Python 标准库、`NumPy` 与 `PyTorch`（本地三维交互网页基于原生 HTML5 Canvas 与 Python 标准库 `http.server`，无需 Node.js、无需额外 Web 框架或外部 CDN）：

| 组件 | 最低版本要求 | 本项目实测环境参考 | 说明 |
|---|---|---|---|
| **操作系统** | Windows 10/11、Linux、macOS | Windows 11 (x64) | 提供 PowerShell 启动脚本，跨平台支持 CLI |
| **Python** | `>= 3.11` | `3.12.15` | 推荐使用 3.11 或 3.12 |
| **PyTorch** | `>= 2.3` | `2.11.0+cu128` | 推荐安装 CUDA 版本加速双向搜索；支持 CPU 回退 |
| **CUDA / 显卡** | 可选（推荐 `>= 4 GB` 显存） | RTX 4060 Laptop (8 GiB, CUDA 12.8) | 在线求解峰值显存 `< 300 MiB`，训练峰值约 `1.07 GiB` |
| **NumPy** | `>= 1.26` | `2.2.6` | 魔方置换群运算与状态编码 |
| **PyArrow** | `>= 15`（可选） | `26.0.0` | **仅**在重新从原始 `.feather` 构建连接组子图时需要；直接运行网页与推理无需安装 |

> 仓库 `models/` 目录已内置训练并验收好的便携推理权重（含默认 4,096 节点模型 `models/malecns-cube-xl.pt`，约 `28.6 MB`），**克隆仓库后无需下载约 1.1 GB 的原始连接组文件即可直接启动演示**。

### 2. 安装方式一：使用 Conda 创建项目内独立虚拟环境（推荐）

可在项目目录内创建独立的 `.venv` Conda 环境（已被 `.gitignore` 忽略，完全隔离外部环境）：

```powershell
conda create -p .\.venv python=3.12 -y
conda activate .\.venv
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

或使用仓库提供的 `environment.yml` 创建全局命名环境：

```powershell
conda env create -f environment.yml
conda activate malecns-cube
```

### 3. 安装方式二：使用 Python `venv` 虚拟环境

```powershell
cd MaleCNS
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

### 4. 解释器自动识别与验证

`scripts\run.ps1` 与 `scripts\start.ps1` 会按以下顺序自动查找 Python 解释器：
1. 环境变量 `$env:MALECNS_PYTHON`（如需强制指定其它虚拟环境，可执行 `$env:MALECNS_PYTHON = "你的路径\python.exe"`）；
2. 项目根目录下的独立虚拟环境（Conda `.venv\python.exe` 或标准 `.venv\Scripts\python.exe`）；
3. 当前终端已激活环境（`PATH` 中的 `python`）。

安装完成后运行自检，确认依赖与 GPU 识别正常：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 doctor
```

---

## 快速启动

独立推理模型已随仓库导出，在 PowerShell 中执行以下命令即可默认加载 4,096 节点宽端口 XL 模型并打开本地交互页面：

```powershell
# 若系统未开启 PowerShell 脚本权限，推荐使用此命令直接启动：
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1

# 或为当前用户一次性开启本地脚本权限（无需管理员）后直接运行：
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
.\scripts\start.ps1
```

浏览器自动打开 <http://127.0.0.1:8765>，按 `Ctrl+C` 停止服务。本地服务仅绑定 `127.0.0.1`，仅依赖 Python 标准库、NumPy 与 PyTorch，无需额外 Web 框架或外部 CDN。

页面支持：
- **三维交互与任意步数打乱**：鼠标拖拽旋转视角、滚轮缩放、六面顺/逆/半转按钮与键盘快捷键（`U/R/F/D/L/B`，按住 `Shift` 逆转）、1～5,000 步一键随机打乱（超过 30 步长打乱瞬时完成状态演化，最高支持导入 10,000 步序列）及六面实时展开图。
- **MaleCNS 在线求解**：从当前魔方状态重建输入并异步求解，支持实时查看扩展/生成状态数与耗时、中途取消任务，以及在允许范围内调节搜索时间（0.1～60 秒）、最大扩展数（1～300,000）与启发式权重（0～25）。
- **回放与导入/导出**：找到解后自动校验并播放三维复原动画，支持单步前进/后退、时间线点击跳转及 JSON 回放文件导入/导出。

启动时的默认真实图模型查找优先级（自动拒绝合成图、重连对照图与普通 MLP）：
1. `models/malecns-cube-xl.pt`：**4,096 节点 / 512 端口默认部署模型**（默认预设：双向搜索、60 秒、200,000 次扩展、启发式权重 15.0、批量扩展 128）。
2. `models/malecns-cube-large.pt`：2,048 节点回退模型（默认预设：单向搜索、15 秒、100,000 次扩展、权重 5.0、批量 32）。
3. `models/malecns-cube.pt`：256 节点轻量回退模型（默认预设：单向搜索、15 秒、20,000 次扩展、权重 1.5、批量 1）。
4. `runs/` 下保留的历史真实图检查点。

如需显式指定模型、推理设备或端口：

```powershell
.\scripts\run.ps1 app --checkpoint models/malecns-cube-xl.pt --device auto --port 8765
.\scripts\run.ps1 app --checkpoint models/malecns-cube-large.pt --device cpu --port 8766 --no-open
```

---

## 核心实验与模型演进摘要

| 模型阶段 | 真实子图规模 | 端口 / 参数量 | 训练方法 | 搜索协议与默认预算 | 独立求解验收结果 |
|---|---:|---:|---|---|---|
| **Small（保留）** | 256 节点 / 4,240 边 | 16 / 9,969 | Depth-4 监督 + 2,000 步价值迭代 | 单向 A*，15s / 20k / batch 1 / w=1.5 | 浅层测试 MAE 0.3058；四步实测复原 |
| **Large（保留）** | 2,048 节点 / 141,849 边 | 128 / 444,570 | Depth-5 监督 30 轮 + 12,000 步价值迭代 | 单向 A*，15s / 100k / batch 32 / w=5.0 | Seed 4210（10/12/14 步）：**8/15（53.3%）** |
| **XL（当前默认）** | **4,096 节点 / 396,317 边** | **512 / 3,171,870** | **无损扩容迁移 + 标准单步 Bellman 价值迭代（AMP + 余弦退火）** | **双向加权 A*，60s / 200k / batch 128 / w=15.0** | **Seed 4215（10～5,000 步）：80/80（100.0%）** |

关键设计与工程要点（算法简洁直观，便于课程展示与答辩）：
- **宽端口连接组扩容（`ports: 128 → 512`）**：4,096 节点图的 FP16 连接矩阵（`32 MiB`）恰好常驻 RTX 4060 Laptop 的 L2 缓存；将输入/输出端口扩充至 512 个并配 2,048 维适配层，消除了深层状态在神经元上限截断处的饱和瓶颈，使浅层测试 MAE 降至 `0.2603`。
- **标准单步 Bellman 价值迭代**：沿用教科书式的目标网络单步自举 $y(s)=1+\min_a V_{\text{target}}(T(s,a))$（混入 25% 精确浅层锚点），配合 PyTorch 原生 `autocast` 混合精度与余弦学习率衰减稳步收敛。
- **批量双向加权 A* 与同面剪枝**：利用魔方置换群左平移不变性，前向与反向搜索共用同一个连接组网络批量估值，结合避免连续转动同一面的基础剪枝（18 减至 15 动作）与适配深层估值斜率的启发式权重（`w=15.0`），实现百步至五千步任意打乱的快速复原。

---

## 常用命令

环境检查与全套单元测试（123 项测试）：

```powershell
.\scripts\run.ps1 doctor
.\scripts\run.ps1 test
```

命令行直接求解与导出独立离线三维回放 HTML（`--search-strategy auto` 会按模型节点数自动选用双向搜索及默认参数）：

```powershell
.\scripts\run.ps1 solve --scramble "R U F' L2 D B2 R' U2 F D'" --checkpoint models/malecns-cube-xl.pt
.\scripts\run.ps1 visualize --scramble "R U F' L2 D B2" --checkpoint models/malecns-cube-xl.pt --output runs/xl-replay.html --no-open
```

模型训练、扩容、评估与导出：

```powershell
# 1. 2048 节点监督预训练与价值迭代
.\scripts\run.ps1 train --config configs/connectome-large-supervised.toml --device cuda
.\scripts\run.ps1 train-value --config configs/connectome-large-value.toml --device cuda

# 2. 扩容至 4096 节点，再拓宽至 512 端口 / 2048 隐藏层并运行标准价值迭代
.\scripts\run.ps1 expand-model --checkpoint models/malecns-cube-large.pt --graph data/processed/malecns-4096.npz --encoder-hidden 1024 --readout-hidden 1024 --new-edge-logscale -2 --output runs/xl-initialization/model.pt
.\scripts\run.ps1 train-value --config configs/connectome-xl-value.toml --device cuda
.\scripts\run.ps1 expand-model --checkpoint runs/xl-value/last.pt --graph data/processed/malecns-4096.npz --ports 512 --encoder-hidden 2048 --readout-hidden 2048 --output runs/xl-wide-initialization/model.pt
.\scripts\run.ps1 train-value --config configs/connectome-xl-wide-value.toml --device cuda

# 3. 10～5000 步独立搜索验收与默认推理模型导出
.\scripts\run.ps1 evaluate-search --checkpoint models/malecns-cube-xl.pt --dataset data/processed/shallow-depth5.npz --validation-manifest runs/xl-wide-value/manifest.json --search-strategy bidirectional --depths 10 14 20 25 30 100 1000 5000 --samples-per-depth 10 --seed 4215 --max-seconds 60 --max-expansions 200000 --heuristic-weight 15.0 --expansion-batch-size 128 --device cuda --output runs/xl-wide-value/arbitrary-scramble-acceptance.json
.\scripts\run.ps1 export-model --checkpoint runs/xl-wide-value/best.pt --output models/malecns-cube-xl.pt --force
```

---

## 真实连接组与建模边界

- **数据来源**：官方公开 [MaleCNS v1.0 下载页](https://male-cns.janelia.org/download/)（CC-BY-4.0），原始 Feather 文件与 SHA-256 清单保存在 `data/raw/download-manifest.json`，无需 API Token。导出后的 `models/*.pt` 已内嵌真实子图结构，推理交付无需附带约 1.1 GB 原始文件。
- **子图构建**：筛选 `status=Traced`、`superclass=cb_intrinsic` 且递质满足简化符号约定的神经元，按确定性 body ID 排序提取诱导子图并移除孤立点；不代表生物视觉或运动功能回路。
- **动力学与符号约定**：乙酰胆碱（ACh）取正号，GABA/谷氨酸/组胺取负号，多巴胺等调制递质与未知递质排除。循环传播在稠密矩阵上仅对真实边赋可学习正缩放，无边位置恒为零且无参数。模型训练的是模拟网络参数，不模拟脉冲、受体动力学或生物局部可塑性。

---

## 项目目录结构

```text
MaleCNS/
├── configs/                # 256 / 2048 / 4096 各阶段监督与标准价值迭代配置（TOML）
├── data/
│   ├── raw/                # 官方 MaleCNS v1.0 原始 Feather 数据与 SHA-256 清单
│   └── processed/          # 真实连接组子图（256/2048/4096）与精确 BFS 数据集（depth 4/5）
├── docs/                   # 项目架构、训练指南、实验记录、课程实验报告、汇报 PPT 与原理深度解读
│   ├── MaleCNS实验报告.docx                            # 按课程论文模板排版的双栏正式实验报告（Word 原生公式与白底图表）
│   ├── MaleCNS实验报告.md                              # 课程正式实验报告对应 Markdown 源稿
│   ├── 汇报PPT_MaleCNS果蝇连接组魔方求解项目总结.md  # 课堂汇报 PPT 文稿（含 5 张高清中文图表）
│   ├── MaleCNS项目训练原理与核心概念深度解读.md      # 原理推导、维度流与答辩高频 10 问速查
│   ├── PROJECT.md          # 正式项目使用、接口、跨机部署与故障排查
│   ├── TRAINING.md         # 数据生成、监督预训练、无损扩容与标准价值迭代指南
│   ├── XL_MODEL.md         # 4096 节点宽端口扩容、训练分析与 10～5000 步验收报告
│   ├── LARGE_MODEL.md      # 2048 节点扩容训练与验收记录
│   ├── REAL_EXPERIMENTS.md # 256 节点真实图 / 冻结图 / 重连图 / MLP 多种子对照实验
│   ├── RUBIK_ML_RESEARCH.md# 魔方机器学习文献调研与策略对比
│   └── assets/             # 训练分析曲线、汇报高清图表与实验报告印刷级白底图表资源
├── models/                 # 可独立分发的真实图推理权重（.pt）与模型卡（.json）
├── runs/                   # 按阶段归档的训练检查点、指标日志与独立验收报告
├── scripts/                # 启动入口（start.ps1）、CLI 包装器（run.ps1）及分析校验脚本
├── src/malecns_cube/       # 核心包：魔方群、连接组导入、估值网络、价值迭代、双向搜索与 Web 界面
├── tests/                  # 127 项自动化单元测试（规则、拓扑约束、数据隔离、搜索与服务）
├── environment.yml         # Conda 一键环境配置文件
├── requirements.txt        # pip 依赖列表
└── pyproject.toml          # 包构建与依赖声明
```

若系统限制 PowerShell 脚本执行策略，可使用单次子进程启动（不修改系统策略）：
`powershell -NoProfile -ExecutionPolicy Bypass -File D:\MaleCNS\scripts\start.ps1`
