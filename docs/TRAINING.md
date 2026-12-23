# 训练、扩容与评估完整指南

本指南说明从原始 MaleCNS 数据导入连接组子图、生成精确浅层 BFS 数据集，到运行监督预训练、跨节点/跨端口无损模型扩容、标准单步 Bellman 价值迭代，以及执行任意步数打乱独立验收的完整流程。整套训练流程仅使用课程标准方法（监督学习 + 带目标网络的单步 Bellman 拟合价值迭代），清晰易懂且易于复现。

---

## 1. 环境检查与数据准备

在项目根目录运行环境诊断与自动测试：

```bash
python -m malecns_cube doctor
python -m malecns_cube test
```

### 1.1 连接组子图导入（需要 `pyarrow`）

工作区 `data/raw/` 已包含官方 MaleCNS v1.0 Feather 文件，`data/processed/` 已生成 `malecns-256.npz`、`malecns-2048.npz` 与 `malecns-4096.npz`。如需从原始数据重新导入或审计端口可达性：

```powershell
python -m malecns_cube download-data
python -m malecns_cube import-graph --max-nodes 2048 --min-synapses 1 --output data/processed/malecns-2048.npz
python -m malecns_cube import-graph --max-nodes 4096 --min-synapses 1 --output data/processed/malecns-4096.npz
python -m malecns_cube inspect-graph --graph data/processed/malecns-4096.npz --ports 512 --internal-steps 12
```

### 1.2 精确浅层 BFS 距离数据集

项目采用 18 动作面转动度量（HTM，顺转、逆转、半转均计 1 步）。工作区已生成深度 4（46,741 状态）与深度 5（621,649 状态）精确数据集；复原态固定留在训练集，三个划分按实际状态去重隔离并记录双 SHA-256 指纹：

```powershell
python -m malecns_cube build-dataset --depth 4 --max-states 100000 --seed 42 --output data/processed/shallow-depth4.npz
python -m malecns_cube build-dataset --depth 5 --max-states 700000 --seed 42 --output data/processed/shallow-depth5.npz
```

> 不要直接将完整 BFS 深度调至 7 以上（状态数呈指数爆炸），也绝不能把随机打乱步数当作精确最短距离标签。

---

## 2. 配置文件一览

`configs/` 目录按模型演进阶段组织为 6 份配置：

| 配置文件 | 子图节点数 | 端口 / 参数量 | 数据集 | 训练阶段与用途 |
|---|---:|---:|---|---|
| `connectome-supervised.toml` | 256 | 16 / 9,969 | `shallow-depth4.npz` | 小模型阶段 1：浅层精确距离监督预训练 |
| `connectome-value.toml` | 256 | 16 / 9,969 | `shallow-depth4.npz` | 小模型阶段 2：单步 Bellman 价值迭代 |
| `connectome-large-supervised.toml` | 2,048 | 128 / 444,570 | `shallow-depth5.npz` | 大模型阶段 1：30 轮精确距离监督预训练 |
| `connectome-large-value.toml` | 2,048 | 128 / 444,570 | `shallow-depth5.npz` | 大模型阶段 2：12,000 步带搜索验证的价值迭代 |
| `connectome-xl-value.toml` | 4,096 | 128 / 1,001,630 | `shallow-depth5.npz` | XL 阶段 1：4,096 节点扩容后的 60,000 步价值迭代 |
| `connectome-xl-wide-value.toml` | 4,096 | **512 / 3,171,870** | `shallow-depth5.npz` | **XL 阶段 2（最终默认）**：512 宽端口扩容后的 12,000 步混合精度价值迭代 |

所有训练命令均具备覆盖保护：目标输出目录非空时会拒绝直接覆写，重复实验请传入新的 `--output`。

---

## 3. 训练与扩容工作流

### 3.1 监督预训练与标准单步价值迭代（以 2,048 节点为例）

```powershell
python -m malecns_cube train --config configs/connectome-large-supervised.toml --device cuda --output runs/large-supervised-new
python -m malecns_cube train-value --config configs/connectome-large-value.toml --device cuda --output runs/large-value-new
```

`train-value` 采用经典 DeepCubeA 风格的单步 Bellman 目标更新：
- 对随机打乱采样状态计算 $y(s) = 1 + \min_{a} V_{\text{target}}(T(s, a))$（若 $s$ 已复原，目标显式置 0）；
- 每批混入 `25%` 精确浅层 BFS 锚点以稳定零点与近端尺度；
- 可在配置中开启 PyTorch 标准混合精度（`amp = true`）与余弦退火学习率（`min_learning_rate`）；
- 支持基于完整训练快照 `last.pt` 的断点续训（`--steps` 为累计总更新预算）：

```powershell
python -m malecns_cube train-value --config configs/connectome-large-value.toml --steps 12000 --device cuda --output runs/large-value-new --resume runs/large-value-new/last.pt
```

每个价值迭代目录保存三类检查点：
- `best.pt`：精确浅层验证集 MAE 最优模型；
- `best-search.pt`：固定深层搜索验证集复原表现最优模型（排除未训练的第 0 步扩容起点）；
- `last.pt`：包含在线网络、目标网络、Adam 优化器、梯度缩放器与随机数状态的完整恢复快照。

### 3.2 跨规模与跨端口无损热启动扩容（`expand-model`）

`expand-model` 支持两类函数近似保持的无损热启动迁移：
1. **节点扩容（2,048 → 4,096）**：保留旧神经元 body ID、递质符号、节点偏置与更新系数，对入度归一化变化做精确逆向补偿以保持旧边有效权重，并为新增真实边赋较小初始缩放（`new_edge_logscale = -2.0`）。
2. **端口与适配层拓宽（`--ports 512 --encoder-hidden 2048 --readout-hidden 2048`）**：在不改动任何原有神经元与循环连接权重（旧边误差严格为 `0.0`）的前提下，将连接组输入/输出端口由 128 扩充至 512 个互不重叠的真实神经元，新增编码器输出偏置初始化为负值以使初始 `softplus` 注入近似为零，再接标准价值迭代快速释放大容量表征潜力：

```powershell
# 第一步：2048 节点扩容至 4096 节点并训练
python -m malecns_cube expand-model --checkpoint models/malecns-cube-large.pt --graph data/processed/malecns-4096.npz --encoder-hidden 1024 --readout-hidden 1024 --new-edge-logscale -2 --output runs/xl-init-new/model.pt
python -m malecns_cube train-value --config configs/connectome-xl-value.toml --device cuda --output runs/xl-value-new

# 第二步：拓宽至 512 端口 / 2048 隐藏层（317 万参数）并运行混合精度价值迭代
python -m malecns_cube expand-model --checkpoint runs/xl-value/last.pt --graph data/processed/malecns-4096.npz --ports 512 --encoder-hidden 2048 --readout-hidden 2048 --output runs/xl-wide-init-new/model.pt
python -m malecns_cube train-value --config configs/connectome-xl-wide-value.toml --device cuda --output runs/xl-wide-value-new
```

---

## 4. 模型评估、独立验收与导出

### 4.1 浅层精确距离误差评估

必须传入与检查点训练时一致的数据集（指纹不一致会被自动拦截）：

```powershell
python -m malecns_cube evaluate --checkpoint models/malecns-cube-xl.pt --dataset data/processed/shallow-depth5.npz --device cuda
```

### 4.2 任意步数深打乱独立搜索验收（`evaluate-search`）

自动排除完整精确数据集以及训练验证集的父状态与全部 18 个后继，支持对任意步数（如 `10` 至 `5,000` 步）随机打乱状态进行双向搜索验收与逐动作回放核验：

```powershell
python -m malecns_cube evaluate-search --checkpoint models/malecns-cube-xl.pt --dataset data/processed/shallow-depth5.npz --validation-manifest runs/xl-wide-value/manifest.json --search-strategy bidirectional --depths 10 14 20 25 30 100 1000 5000 --samples-per-depth 10 --seed 4215 --max-seconds 60 --max-expansions 200000 --heuristic-weight 15.0 --expansion-batch-size 128 --device cuda --output runs/xl-wide-value/arbitrary-scramble-acceptance.json
```

### 4.3 导出便携推理模型

```powershell
python -m malecns_cube export-model --checkpoint runs/xl-wide-value/best.pt --output models/malecns-cube-xl.pt --force
```

---

## 5. 各阶段历史实测记录参考

- **256 节点对照与试点**：`runs/course-supervised`（最佳验证 MAE 0.3179）、`runs/course-value-pilot`（第 100 步测试 MAE 0.3058）及 4 组×3 种子拓扑对照见 [真实图对照实验](REAL_EXPERIMENTS.md)。
- **2,048 节点扩容训练**：30 轮监督 + 12,000 步价值迭代（合计约 36.94 分钟），独立验收 8/15，详见 [2048 节点扩容说明](LARGE_MODEL.md)。
- **4,096 节点宽端口扩容与任意步数复原**：60,000 步基础价值迭代 + 512 端口无损扩容 + 12,000 步混合精度价值迭代，浅层测试 MAE 降至 **0.2603**，10～5,000 步共 80 状态独立验收 **80/80（100.0%）**，详见 [4096 节点模型报告](XL_MODEL.md)。
