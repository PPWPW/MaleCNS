# MaleCNS Cube

基于**果蝇真实连接组（MaleCNS v1.0）**约束循环神经网络与**批量双向加权 A\*** 搜索的三阶魔方求解器及本地三维交互系统。

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/Connectome-MaleCNS%20v1.0%20(CC--BY--4.0)-2ea44f)](https://male-cns.janelia.org/download/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p align="center">
  <img src="docs/assets/embodied-live-demo.png" alt="MaleCNS 具身果蝇三维魔方求解与 141k 神经元图谱" width="92%" />
  <br />
  <sub>具身果蝇三维演示视图（<code>/embodied</code>）：左为 3D 果蝇操作魔方实时舞台，右为 141k MaleCNS 神经元解剖图谱与脉冲放电追踪。</sub>
</p>

## 核心亮点

- **真实生物连接组硬约束**：以果蝇中央脑 **4,096 个真实神经元、396,317 条有向突触** 构建循环网络，严格固定拓扑与递质兴奋/抑制符号，仅训练突触幅值缩放与编解码接口（3.17M 参数）。
- **纯神经启发式 + 双向搜索**：模型只预测到复原态的步数估值，复原序列完全由批量双向加权 A\* 生成，**不调用 Kociemba 或模式数据库（PDB）**。
- **任意步数 100% 实测复原**：在 **10～5,000 步共 80 个独立随机打乱状态** 上实现 **80/80（100%）** 全复原（中位耗时 **5.60 秒**、平均解长 **30.45 步**，全部逐动作回放校验）。
- **双视图本地 3D 演示**：零前端框架依赖，提供经典魔方视图（`/`，支持 1～5,000 步打乱、多权重 `w` 对比、JSON 回放）与具身果蝇实时神经脉冲视图（`/embodied`）。
- **开箱即用**：仓库通过 Git LFS 内置已验收的推理权重（`models/malecns-cube-xl.pt`），**无需下载 1.1 GB 原始连接组文件即可直接运行**。

---

## 快速开始

> **环境要求**：`Python >= 3.11` · `PyTorch >= 2.3`（推荐 CUDA，无 GPU 自动回退 CPU）· `NumPy >= 1.26`

### 1. 克隆与安装

推理权重与神经元图谱由 [Git LFS](https://git-lfs.com/) 管理，请先确保已启用 Git LFS：

```bash
git lfs install
git clone https://github.com/PPWPW/MaleCNS.git
cd MaleCNS
git lfs pull
```

使用 Conda 创建项目内虚拟环境并安装（或改用 `python -m venv .venv`）：

```powershell
conda create -p .\.venv python=3.12 -y
conda activate .\.venv
pip install torch --index-url https://download.pytorch.org/whl/cu128  # CPU 环境改用 pip install torch
pip install -r requirements.txt
pip install -e .
```

### 2. 启动三维交互演示

**Windows 一键启动**：双击根目录 `start.cmd`，或在终端执行：

```powershell
.\start.cmd                  # 经典三维魔方视图（http://127.0.0.1:8765/）
.\start.cmd --view embodied  # 具身果蝇 + 141k 神经元实时脉冲视图（/embodied）
```

**跨平台命令行启动（Windows / Linux / macOS）**：

```bash
python -m malecns_cube app --device auto --port 8765
python -m malecns_cube app --view embodied --device auto --port 8765
```

### 3. 命令行求解与测试

```bash
# 命令行求解指定打乱序列
python -m malecns_cube solve --scramble "R U F' L2 D B2 R' U2 F D'" --checkpoint models/malecns-cube-xl.pt

# 环境自检 & 运行 127 项单元测试
python -m malecns_cube doctor
python -m malecns_cube test
```

---

## 方法与实验结果

<p align="center">
  <img src="docs/assets/framework.png" alt="MaleCNS 网络结构与批量双向加权 A* 搜索框架" width="88%" />
</p>

网络将 54 色块魔方编码为 324 维 One-Hot 向量，经 512 宽端口注入 4,096 节点真实连接组进行 $T=12$ 步循环更新并读出标量距离估值；训练采用 **Depth-5 精确 BFS 监督 + 锚定单步 Bellman 拟合价值迭代（AMP + 余弦退火）**；推理时利用魔方群左平移不变性复用同一 FP16 缓存网络执行双向加权 A\* 搜索。

| 模型版本 | 真实连接组规模 | 端口 / 参数量 | 默认搜索策略 | 独立验收结果 |
|---|---:|---:|---|---|
| Small（保留） | 256 节点 / 4,240 边 | 16 / 9.97K | 单向 A\*（`w=1.5`） | 浅层测试 MAE `0.3058` |
| Large（保留） | 2,048 节点 / 141,849 边 | 128 / 445K | 单向 A\*（`w=5.0`） | 10–14 步：`8/15`（53.3%） |
| **XL（默认）** | **4,096 节点 / 396,317 边** | **512 / 3.17M** | **双向 A\*（`w=15.0`，batch 128）** | **10–5,000 步：`80/80`（100%）** |

<p align="center">
  <img src="docs/assets/acceptance-80.png" alt="10-5000步共80个独立状态验收结果与FP16加速" width="92%" />
</p>

> 完整训练复现命令、无损扩容原理、消融实验与 256 节点拓扑对照记录详见 `docs/` 目录（[训练指南](docs/TRAINING.md) · [XL 模型报告](docs/XL_MODEL.md) · [系统架构](docs/PROJECT.md)）。

---

## 目录结构

```text
MaleCNS/
├── start.cmd            # Windows 一键启动入口
├── models/              # 内置便携推理权重（XL / Large / Small，Git LFS）
├── src/malecns_cube/    # 核心包：魔方群、连接组网络、价值迭代、双向搜索、双视图 Web 演示
├── configs/             # 各阶段模型训练配置（TOML）
├── scripts/             # 实验指标审计与诊断脚本
├── tests/               # 127 项自动化单元测试
├── runs/                # 归档的训练日志与独立验收 JSON
└── docs/                # 架构文档、训练指南、实验报告与图表资源
```

---

## 说明与开源协议

- **研究边界**：连接组子图按确定性规则提取自中央脑，不代表生物视觉/运动功能回路，也不模拟生物脉冲与局部可塑性；加权 A\* 旨在预算内快速找到合法复原路径，不保证步数最短。
- **许可协议**：源代码基于 [MIT License](LICENSE) 开源；原始连接组数据来自 HHMI Janelia 公开的 [MaleCNS v1.0](https://male-cns.janelia.org/download/)（CC-BY-4.0），二次分发请保留出处署名。
