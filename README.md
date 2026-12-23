# MaleCNS Cube

> 基于果蝇真实连接组（MaleCNS v1.0）约束循环神经网络与批量双向加权 A* 搜索的三阶魔方求解器及三维交互可视化系统

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/Connectome-MaleCNS%20v1.0%20(CC--BY--4.0)-2ea44f)](https://male-cns.janelia.org/download/)
[![Tests](https://img.shields.io/badge/Tests-127%20passed-brightgreen)](#单元测试与校验)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p align="center">
  <img src="docs/assets/embodied-live-demo.png" alt="MaleCNS 具身果蝇三维求解演示与 141k 神经元解剖图谱" width="92%" />
  <br />
  <sub>本地三维具身果蝇演示视图（<code>/embodied</code>）：左侧为果蝇求解三阶魔方的实时三维交互舞台，右侧为 141k MaleCNS 真实神经元胞体解剖图谱与求解脉冲追踪。</sub>
</p>

---

## 项目简介

**MaleCNS Cube** 探索一个交叉问题：将深度网络的核心隐藏层替换为**雄性果蝇中枢神经系统真实连接组（HHMI Janelia MaleCNS v1.0）**的诱导子图——严格锁死神经元之间的真实有向连接拓扑与神经递质兴奋/抑制符号，仅学习已有突触的幅值缩放、节点动力学参数与输入/输出端口适配层——能否有效学习三阶魔方到复原态的面转动距离（Half-Turn Metric, HTM）估值，并在有预算搜索下复原任意步数打乱？

本项目实现了从**真实连接组子图提取 → 精确浅层 BFS 监督预训练 → 无损跨规模/跨端口扩容 → 锚定单步 Bellman 拟合价值迭代 → 批量双向加权 A* 搜索引擎 → 本地双视图三维交互演示**的完整工程闭环：

- **真实生物结构硬约束**：默认部署模型 `models/malecns-cube-xl.pt` 基于 **4,096 个真实果蝇中央脑神经元、396,317 条真实有向突触连接**，配 **512 输入 / 512 输出神经元端口** 与 2,048 维编解码适配层，共 **3,171,870 个可训练参数**；无连接位置恒为零且无参数，递质符号通过 `softplus` 正缩放严格保持不变。
- **零外部魔方求解器**：模型仅输出状态到复原态的标量距离估值 $h_\theta(s) \ge 0$，复原动作序列完全由该估值引导的标准批量双向加权 A* 搜索生成，不调用任何 Kociemba 算法、群论公式库或模式数据库（PDB）。
- **任意步数打乱 100% 实测复原**：在覆盖 **10、14、20、25、30、100、1,000、5,000 步共 80 个严格隔离的独立打乱状态** 上实现 **80/80（100.0%）** 全复原，中位求解耗时 **5.60 秒**、平均耗时 **7.70 秒**、平均解长 **30.45 步（HTM）**，全部路径通过逐动作回放校验，浅层精确测试集 MAE 低至 **0.2603**。
- **零前端依赖双视图 3D 演示**：基于纯 Python 标准库 `http.server` + 原生 HTML5 Canvas/WebGL，提供**经典三维魔方视图（`/`）**与**具身果蝇实时神经脉冲视图（`/embodied`）**，支持 1～5,000 步打乱、在线异步求解、不同启发式权重 `w` 同状态对比、回放导入导出与离线 HTML 导出。
- **开箱即用**：仓库通过 Git LFS 内置已训练并验收的便携推理权重（`models/malecns-cube-xl.pt`，约 28.6 MB，并保留 `large` / `small` 轻量回退权重）与 141k 神经元解剖图谱（`src/malecns_cube/malecns_anatomy.npz`），**克隆后无需下载约 1.1 GB 原始连接组数据即可直接启动演示**。

---

## 核心架构与原理

<p align="center">
  <img src="docs/assets/framework.png" alt="MaleCNS 真实连接组循环估值网络与批量双向加权 A* 搜索框架" width="90%" />
</p>

1. **连接组约束循环估值网络（`models.py`）**：
   - 将三阶魔方 54 个色块编码为 $54 \times 6 = 324$ 维 One-Hot 向量，消除颜色编号数值偏置；
   - 经输入适配层（`324 → 2048 → 512`）注入 512 个互不重叠的真实输入端口神经元；
   - 在固定拓扑与固定递质符号（ACh 取正号，GABA / 谷氨酸 / 组胺取负号）的 4,096 节点有向连接图上进行 $T = 12$ 步泄漏积分动力学更新，活动值截断在 $[0, 5.0]$；
   - 从另外 512 个输出端口神经元读出（`512 → 2048 → 1`），经 `softplus` 输出非负距离估值。
2. **两阶段训练与零误差无损扩容（`train.py`、`expand_model.py`、`value_iteration.py`）**：
   - **浅层精确监督**：从复原态逐层 BFS 生成 0～5 步共 **621,649 个精确最短距离状态** 建立近端标尺；
   - **跨节点与跨端口无损扩容**：支持将已训练模型从 2,048 节点平滑迁移至 4,096 节点，并进一步零误差（旧边误差严格为 `0.0`）拓宽端口（`128 → 512`）与适配层（`1024 → 2048`），将输入端口截断饱和率降低 **4.0 倍**（`57.4% → 14.3%`）；
   - **锚定单步 Bellman 拟合价值迭代**：对随机打乱状态采用单步目标网络自举 $y(s) = 1 + \min_a V_{\text{target}}(T(s, a))$，每批混入 25% 精确浅层锚点，结合 FP16 混合精度与余弦退火稳步收敛（单卡 RTX 4060 Laptop 约 66 分钟完成宽端口精调）。
3. **批量双向加权 A* 与硬件缓存加速（`bidirectional_search.py`）**：
   - 利用魔方置换群左平移不变性（$r = p_0^{-1} \circ q$），前向与反向前沿共享同一个估值网络，同步加入同面连续转动剪枝（18 动作减至 15）；
   - 4,096 节点 FP16 有效连接矩阵恰好占 **32 MiB**，可常驻显卡 L2 缓存；结合评估态矩阵缓存，1,800 状态单批推理中位延迟由 `95.7 ms` 降至 **`36.4 ms`（2.63× 加速）**。

---

## 环境要求与快速部署

### 1. 环境要求

| 组件 | 最低要求 | 实测参考环境 | 说明 |
|---|---|---|---|
| **操作系统** | Windows 10/11、Linux、macOS | Windows 11 (x64) | Windows 支持根目录 `start.cmd` 一键启动，全平台支持 CLI |
| **Python** | `>= 3.11` | `3.12.15` | 推荐使用 Python 3.11 或 3.12 |
| **PyTorch** | `>= 2.3` | `2.11.0+cu128` | 推荐安装 CUDA 版本加速双向搜索；无 GPU 自动回退 CPU |
| **显卡（可选）** | 推荐 `>= 4 GB` 显存 | RTX 4060 Laptop (8 GiB) | 在线求解峰值显存 `< 300 MiB`，训练峰值约 `1.07 GiB` |
| **NumPy** | `>= 1.26` | `2.2.6` | 魔方置换群运算与状态编码 |
| **PyArrow（可选）** | `>= 15` | `26.0.0` | **仅**从原始 `.feather` 重新构建连接组子图时需要 |

### 2. 克隆仓库（需启用 Git LFS）

推理权重（`models/*.pt`）与解剖图谱（`src/malecns_cube/malecns_anatomy.npz`）通过 Git LFS 管理，克隆时请确保已安装 [Git LFS](https://git-lfs.com/)：

```bash
git lfs install
git clone https://github.com/PPWPW/MaleCNS.git
cd MaleCNS
git lfs pull
```

### 3. 安装依赖

#### 方式一：使用 Conda（推荐）

在项目根目录创建独立虚拟环境 `.venv`：

```powershell
conda create -p .\.venv python=3.12 -y
conda activate .\.venv
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

> 若使用 CPU 版 PyTorch，将第 3 行替换为 `pip install torch`；也可直接执行 `conda env create -f environment.yml && conda activate malecns-cube` 一键建环境。

#### 方式二：使用 Python `venv`

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\python.exe -m pip install --upgrade pip
# Linux/macOS: ./.venv/bin/python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

安装完成后执行自检，确认依赖与 GPU 识别正常：

```bash
python -m malecns_cube doctor
```

---

## 快速启动与使用

### 1. 启动三维交互演示页面

- **Windows 一键启动**：直接双击根目录的 **`start.cmd`**，或在终端执行：

```powershell
.\start.cmd                          # 默认启动经典三维视图（http://127.0.0.1:8765/）
.\start.cmd --view embodied          # 启动具身果蝇 + 141k 神经元实时脉冲视图（/embodied）
.\start.cmd --device cpu --port 8766 # 强制使用 CPU 并自定义端口
```

- **全平台命令行启动（Windows / Linux / macOS）**：

```bash
python -m malecns_cube app --device auto --port 8765
python -m malecns_cube app --view embodied --device auto --port 8765
# 安装包后也可直接使用：malecns-cube app
```

服务仅绑定本地环回 `127.0.0.1`，终端按 `Ctrl+C` 停止。未指定 `--checkpoint` 时自动按优先级加载真实 MaleCNS 权重：
1. `models/malecns-cube-xl.pt`（4,096 节点 / 512 端口，默认双向加权 A*、60s、200k 扩展、`w = 15.0`、批量 128）
2. `models/malecns-cube-large.pt`（2,048 节点回退模型）
3. `models/malecns-cube.pt`（256 节点轻量回退模型）

**交互页面主要功能**：
- **经典视图（`/`）**：鼠标旋转/缩放、六面顺/逆/半转按钮及键盘快捷键（`U/R/F/D/L/B`，`Shift` 逆转）、1～5,000 步随机打乱、实时六面展开图、可调搜索预算与权重 `w`、**一键“回到原打乱态”与多权重求解结果对比表**、JSON 回放导入/导出。
- **具身果蝇视图（`/embodied`）**：交互式 3D 果蝇操作魔方舞台 + 141k MaleCNS 神经元三维胞体图谱，求解后调用 `/api/trace` 实时回放每一步动作对应的网络内部神经元脉冲激活。

### 2. 命令行求解与离线回放导出

```bash
# 直接求解指定打乱序列（自动按模型规模选择双向搜索与默认参数）
python -m malecns_cube solve --scramble "R U F' L2 D B2 R' U2 F D'" --checkpoint models/malecns-cube-xl.pt

# 导出单文件离线三维复原回放 HTML
python -m malecns_cube visualize --scramble "R U F' L2 D B2" --checkpoint models/malecns-cube-xl.pt --output runs/xl-replay.html --no-open
```

### 3. 单元测试与校验

```bash
python -m malecns_cube test
```

全套包含 **127 项自动化单元测试**（覆盖魔方置换群公理、真实连接组拓扑/递质符号约束、无损扩容误差检验、数据两跳隔离、单/双向搜索引擎、本地 Web 服务接口及具身果蝇视图）。

---

## 实验结果概览

### 模型演进与独立验收汇总

| 模型阶段 | 真实连接组子图 | 端口 / 可训练参数 | 训练方法 | 默认搜索配置 | 独立验收结果 |
|---|---:|---:|---|---|---|
| **Small**（保留） | 256 节点 / 4,240 边 | 16 / 9,969 | Depth-4 监督 + 2k 步价值迭代 | 单向 A*，15s / 20k / batch 1 / `w=1.5` | 浅层测试 MAE `0.3058`；浅打乱复原 |
| **Large**（保留） | 2,048 节点 / 141,849 边 | 128 / 444,570 | Depth-5 监督 30 轮 + 12k 步价值迭代 | 单向 A*，15s / 100k / batch 32 / `w=5.0` | Seed 4210（10/12/14 步）：**8/15（53.3%）** |
| **XL（默认）** | **4,096 节点 / 396,317 边** | **512 / 3,171,870** | **无损扩容迁移 + 锚定单步 Bellman（AMP + 余弦退火）** | **双向加权 A*，60s / 200k / batch 128 / `w=15.0`** | **Seed 4215（10～5,000 步）：80/80（100.0%）** |

### 10～5,000 步任意打乱独立验收（Seed 4215，80/80 全复原）

在严格排除 621,649 个精确 BFS 状态与全部训练/验证状态的 8 档深度独立测试集上（每档 10 例，共 80 例），XL 模型实现 **100.0% 复原率**，中位耗时 **5.60 秒**，平均解长 **30.45 步**，85.0% 状态在 15 秒内完成、98.8% 状态在 30 秒内完成：

<p align="center">
  <img src="docs/assets/acceptance-80.png" alt="80 个独立任意步数打乱验收解长、耗时 CDF 与 FP16 推理加速" width="94%" />
</p>

<details>
<summary>展开查看：两阶段训练收敛曲线、宽端口饱和度机理分析与 16 状态受控消融阶梯</summary>

#### 两阶段价值迭代收敛曲线
<p align="center">
  <img src="docs/assets/training-curves.png" alt="两阶段精确浅层验证 MAE 与宽端口价值迭代损失收敛曲线" width="90%" />
</p>

#### 宽端口 4.0× 饱和度下降与深层估值斜率分析
将连接组端口由 128 拓宽至 512 后，深层状态的神经元截断饱和比例由 `57.4%` 骤降至 `14.3%`；同时深层估值局部斜率约 $\Delta h / \Delta d \approx 0.2$，定量解释了为何启发式权重 `w = 15.0` 能让加权 A* 高效突破搜索停滞：
<p align="center">
  <img src="docs/assets/saturation-heuristic.png" alt="输入端口饱和比例对比与四代模型估值曲线" width="90%" />
</p>

#### 16 状态统一限时受控消融阶梯（Seed 4215，15s / 200k）
<p align="center">
  <img src="docs/assets/ablation-ladder.png" alt="16 状态受控消融阶梯与权重 w=5 vs w=15 权衡" width="92%" />
</p>

</details>

---

## 从原始数据完整复现训练

如需从零复现数据构建、监督预训练、无损扩容、价值迭代与独立验收（详细参数说明见 [训练与扩容指南](docs/TRAINING.md)）：

```bash
# 1. 下载 MaleCNS v1.0 原始数据（约 1.1 GB，需 pyarrow）并构建真实子图与精确 BFS 数据集
python -m malecns_cube download-data
python -m malecns_cube import-graph --max-nodes 2048 --min-synapses 1 --output data/processed/malecns-2048.npz
python -m malecns_cube import-graph --max-nodes 4096 --min-synapses 1 --output data/processed/malecns-4096.npz
python -m malecns_cube build-dataset --depth 5 --max-states 700000 --seed 42 --output data/processed/shallow-depth5.npz

# 2. 2,048 节点监督预训练与单步 Bellman 价值迭代
python -m malecns_cube train --config configs/connectome-large-supervised.toml --device cuda
python -m malecns_cube train-value --config configs/connectome-large-value.toml --device cuda

# 3. 无损扩容至 4,096 节点，再无损拓宽至 512 端口 / 2,048 隐藏层并运行混合精度价值迭代
python -m malecns_cube expand-model --checkpoint models/malecns-cube-large.pt --graph data/processed/malecns-4096.npz --encoder-hidden 1024 --readout-hidden 1024 --new-edge-logscale -2 --output runs/xl-initialization/model.pt
python -m malecns_cube train-value --config configs/connectome-xl-value.toml --device cuda
python -m malecns_cube expand-model --checkpoint runs/xl-value/last.pt --graph data/processed/malecns-4096.npz --ports 512 --encoder-hidden 2048 --readout-hidden 2048 --output runs/xl-wide-initialization/model.pt
python -m malecns_cube train-value --config configs/connectome-xl-wide-value.toml --device cuda

# 4. 执行 10～5,000 步独立验收并导出便携推理模型
python -m malecns_cube evaluate-search --checkpoint models/malecns-cube-xl.pt --dataset data/processed/shallow-depth5.npz --validation-manifest runs/xl-wide-value/manifest.json --search-strategy bidirectional --depths 10 14 20 25 30 100 1000 5000 --samples-per-depth 10 --seed 4215 --max-seconds 60 --max-expansions 200000 --heuristic-weight 15.0 --expansion-batch-size 128 --device cuda --output runs/xl-wide-value/arbitrary-scramble-acceptance.json
python -m malecns_cube export-model --checkpoint runs/xl-wide-value/best.pt --output models/malecns-cube-xl.pt --force
```

---

## 目录结构与文档导航

```text
MaleCNS/
├── start.cmd                       # Windows 一键启动入口（默认拉起本地三维交互网页）
├── pyproject.toml                  # 包构建与 CLI 入口（malecns-cube）声明
├── requirements.txt                # pip 依赖清单
├── environment.yml                 # Conda 环境配置文件
├── LICENSE                         # MIT 开源协议
├── configs/                        # 256 / 2,048 / 4,096 各阶段监督与价值迭代配置（TOML）
├── data/
│   └── raw/download-manifest.json  # MaleCNS v1.0 官方原始文件 SHA-256 校验清单
├── models/                         # 便携真实图推理权重（.pt，Git LFS）与模型卡（.json）
├── src/malecns_cube/               # 核心源码包
│   ├── cube.py                     # 三阶魔方 54 色块状态与 18 动作置换群（HTM）
│   ├── graph.py / diagnostics.py   # MaleCNS 子图导入、强连通性与端口可达性审计
│   ├── models.py / expand_model.py # 连接组约束循环估值网络、FP16 缓存与无损扩容
│   ├── train.py / value_iteration.py # 精确浅层监督与锚定单步 Bellman 拟合价值迭代
│   ├── search.py / bidirectional_search.py # 单向 / 批量双向加权 A* 搜索引擎
│   ├── anatomy.py / malecns_anatomy.npz # 141k 神经元解剖图谱与脉冲轨迹提取
│   ├── app.py / visualizer.html / embodied.html # 本地 Web 服务与双视图三维交互页面
│   └── cli.py / project.py         # 统一命令行入口与模型导出/校验
├── scripts/                        # 实验指标审计、训练诊断与基线对照脚本
├── runs/                           # 归档的实验协议清单、训练日志与独立验收 JSON
├── tests/                          # 127 项自动化单元测试
└── docs/                           # 技术文档、实验记录与图表资源
```

### 技术文档索引

| 文档 | 内容说明 |
|---|---|
| [项目架构与部署文档](docs/PROJECT.md) | 系统模块职责、Web 服务接口、跨设备部署与常见问题排查 |
| [训练、扩容与评估指南](docs/TRAINING.md) | 原始数据导入、BFS 精确数据集生成、无损扩容与断点续训完整命令 |
| [4096 节点 XL 模型报告](docs/XL_MODEL.md) | 512 宽端口扩容机理、开发集权重选择与 10～5,000 步 80/80 独立验收详情 |
| [2048 节点 Large 模型记录](docs/LARGE_MODEL.md) | 2,048 节点子图扩展、Depth-5 监督与搜索验证机制说明 |
| [256 节点拓扑对照实验](docs/REAL_EXPERIMENTS.md) | 真实图 vs 冻结真实图 vs 保度重连图 vs 等参数 MLP 多种子对照实验 |
| [魔方机器学习文献调研](docs/RUBIK_ML_RESEARCH.md) | 15 篇代表性魔方求解研究梳理与 [BibTeX 引用](docs/rubik_ml_references.bib) |

---

## 科学边界与数据许可

- **生物建模边界**：连接组子图按 `status=Traced`、`superclass=cb_intrinsic` 及确定性 body ID 排序提取诱导子图，不代表生物视觉或运动功能回路；神经递质符号采用受体无关的简化约定（ACh 为正，GABA/Glu/His 为负，排除调制与未知递质）；模型训练采用反向传播优化模拟循环网络参数，不模拟生物脉冲发放或局部可塑性规则。
- **搜索求解边界**：三阶魔方 HTM 群直径为 20 步，80/80 独立验收代表有限留出抽样集上的高可靠复原能力，而非对全部 $4.3 \times 10^{19}$ 状态的数学完备性证明；加权 A* 搜索旨在预算内快速找到合法可行路径，不保证返回最短步数解。
- **数据来源与协议**：本项目源代码基于 [MIT License](LICENSE) 开源；原始连接组数据来自 HHMI Janelia 研究园区公开发布的 [MaleCNS v1.0](https://male-cns.janelia.org/download/)，遵循 **CC-BY-4.0** 协议，二次分发模型与衍生数据时请保留原始数据署名。
