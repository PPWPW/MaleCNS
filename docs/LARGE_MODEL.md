# 扩大 MaleCNS 模型与训练范围

本阶段针对原 256 节点模型在十步以上打乱中容易耗尽搜索预算的问题，扩大真实连接组子图、输入输出映射和训练状态范围。仍采用 MaleCNS 约束的距离估值网络与有预算限制的搜索，不新增对照实验。

**本轮状态：30 轮监督预训练、12,000 次价值迭代、最终求解验收、模型导出与浏览器验收均已完成。** 两阶段累计训练约 36.94 分钟。本次 15 个验收状态成功复原 8 个，原 256 节点权重保留。服务已用普通启动命令加载大型 CUDA 模型。部署的搜索模型来自第 10,000 次更新，精确浅层验证 MAE 为 0.4419351；监督初始化的 0.0732431 是另一份浅层最佳权重的误差，不能写成部署模型误差。后续 4,096 节点长训练见 [XL 训练记录](XL_TRAINING.md)。

## 模型规模与连接约束

| 项目 | 本次配置 |
|---|---|
| 来源 | MaleCNS v1.0，官方已下载 Feather 文件 |
| 真实子图 | 2,048 节点、141,849 条有向连接 |
| 输入 / 输出端口 | 各 128 个 |
| 内部更新次数 | 12 |
| 输入映射隐藏层 | 512 单元 |
| 输出映射隐藏层 | 512 单元 |
| 可训练参数 | 444,570 |
| 图传播实现 | `propagation = "dense"` |
| 模型配置 | `configs/connectome-large-supervised.toml` |

图仍是确定性筛选得到的真实诱导子图：保留 `Traced`、`cb_intrinsic` 且递质能够按当前简化约定赋予符号的神经元，按 body ID 排序取最多 2,048 个，再提取它们之间的原始连接。没有合成、重连或增加内部边。全部 2,048 节点构成一个强连通分量；128 个输入与 128 个输出端口的 16,384 对路径，在 12 次内部更新内均结构可达。这只说明路径存在，实际活动还受连接符号、整流和学习参数影响。

`dense` 表示把原有连接写入一个稠密存储的矩阵，以使用 GPU 矩阵乘法。**未连接位置始终为零，且没有可训练参数。** 它没有把真实稀疏拓扑变成全连接循环网络。可训练的是原有边的正幅值缩放、节点偏置、节点更新系数，以及输入输出映射。原有边的方向与符号保持固定。递质符号仍采用受体无关的简化约定，不能视为每条突触作用的实测结果。

已生成的 `malecns-1024.npz` 也保留供资源调整使用，本次正式训练使用 2,048 节点图。图规模与来源指纹记录在 `runs/large-graph-summary.json`，完整路径诊断在 `runs/large-graph-2048-ports128.json`。

## 数据与训练协议

监督预训练使用从复原态进行完整 BFS 得到的深度 5 数据，共 **621,649 个唯一状态**。采用 18 动作面转动距离（HTM），顺转、逆转和半转各记一步。

| 精确距离 | 状态数 |
|---:|---:|
| 0 | 1 |
| 1 | 18 |
| 2 | 243 |
| 3 | 3,240 |
| 4 | 43,239 |
| 5 | 574,908 |

按实际状态划分训练 497,319、验证 62,165、测试 62,165；复原锚点留在训练集。生成耗时约 5.67 秒，压缩文件 11,575,255 字节。加载器已验证状态不重复、三个划分完整且互斥，以及内容与划分指纹一致。原深度 4 数据保留。本次统计在 `runs/large-dataset-summary.json`。

训练分两个阶段：

1. **监督预训练：** 30 轮，batch 512，Adam 学习率 `1e-3`，按精确距离层平衡采样；根据精确验证集 MAE 保存 `runs/large-supervised/best.pt`。
2. **带精确锚点的拟合价值迭代：** 从上述最佳监督模型初始化，总计 12,000 次更新，batch 256，学习率 `1e-4`。每批 25% 为训练集中的精确锚点，其余使用目标网络产生 Bellman 目标。目标预测 batch 1,024，每 100 次更新同步目标网络，每 500 次更新评估精确验证集。随机生成长度上限从 6 起，每 500 次更新增加 1，达到 16 后保持。配置在 `configs/connectome-large-value.toml`。

深层状态的训练目标是 `1 + min_a V_target(T(s, a))`，复原态目标为零；并非把生成长度作为答案。**随机打乱长度不等于最短复原距离。** 即使避免连续转动同一面，动作之间仍可能抵消。因此 `sampling_max_depth`、`generating_depth` 与平均打乱长度只描述样本生成方式，不能当作精确标签或真实最短距离。

精确验证与测试状态不进入训练；Bellman 采样会同时过滤父状态和全部 18 个后继，避免目标网络看到留出输入。固定深层搜索验证集及其后继也执行同样隔离。

## 浅层误差与深层求解分开选择

价值迭代保留三个不同用途的检查点：

| 文件 | 用途与选择规则 |
|---|---|
| `runs/large-value/best.pt` | 精确浅层验证集 MAE 最小，候选包含第 0 步的监督初始化 |
| `runs/large-value/best-search.pt` | 固定深层验证状态上搜索表现最佳，供求解部署选择 |
| `runs/large-value/last.pt` | 最近一次完整提交的模型、目标网络、优化器与随机数状态，供恢复训练 |

固定搜索验证使用 seed 4206，生成长度 8、10、12、14 各 2 个状态，共 8 个。每 1,000 次更新及训练结束进行搜索评估；每个状态的预算为 3 秒、20,000 次扩展，启发式权重 **5.0**、批量扩展 32。验证状态及其后继与精确数据互斥，且不参与 Bellman 输入。具体动作、状态指纹和协议保存在价值迭代的 `manifest.json` 中。

本项目排序公式是 `f = g + weight * h`，权重 5.0 相当于将 `0.2 * g + h` 整体乘以 5。DeepCubeA 原论文的网页服务为提高速度采用 `lambda = 0.2`；本次借鉴该速度取舍，更多依据模型估值排序，不保证返回最短解，也不据此继承论文模型的求解能力。论文主要魔方实验采用不同设置，不能把网页服务参数当作其最短解实验参数。[原论文：Methods / Web server](https://deepcube.igb.uci.edu/static/files/SolvingTheRubiksCubeWithDeepReinforcementLearningAndSearch_Final.pdf)

固定验证和大型模型正式服务使用相同的权重 5.0、批量扩展 32。服务按模型节点数选择默认值：至少 1,024 节点使用上述大型设置，默认预算为 **15 秒、100,000 次扩展**；原小模型保持权重 1.5、每次扩展 1 个状态、15 秒和 20,000 次扩展。固定验证为减少训练期间开销使用 3 秒和 20,000 次扩展，所以它的成功率不能直接当作页面成功率。

`best-search.pt` 按以下顺序选择：成功数最多；成功状态的生成长度之和最大；成功解总步数最少；成功搜索总扩展数最少；最后才比较浅层验证 MAE。耗时用于报告，不作为有抖动的排序依据。保存 `best-search.pt` 不代表已经出现成功解，须检查报告中的 `has_success_evidence` 或成功数。该固定验证集用于选择检查点，不能同时当作独立测试成功率。

最终采用独立于检查点选择的状态检验较深打乱与回放正确性，使用 `evaluate-search`、seed 4210，生成长度 10、12、14 各 5 个状态，每例 15 秒、100,000 次扩展、权重 5.0、批量扩展 32。生成的状态及全部 18 个后继排除完整精确数据集，并排除固定搜索验证集的父状态与后继群。该验收不参与检查点选择，但**无法保证与训练期间所有在线 Bellman 样本都不重叠**，不能称为严格隔离于全部训练状态的测试集。实际生成长度依然不是最短距离标签。

增加参数和训练范围可能改善启发式，但不能保证十步以上全部成功；有预算限制的搜索仍可能失败，估值也不保证是距离下界，返回路径不保证最短。

## GPU 资源校准

已在 RTX 4060 Laptop、8 GiB 显存上完成本配置的训练步骤校准：

| 项目 | 校准结果 |
|---|---:|
| 价值更新平均耗时 | 约 0.081 秒 / 次 |
| PyTorch 分配显存峰值 | 约 148.9 MiB |
| PyTorch 保留显存峰值 | 178.0 MiB |
| 损失有限性 | 通过 |

原始记录为 `runs/large-resource-profile.json`。这是随机初始化下的硬件校准，不是训练结果。12,000 次更新仅按该速度计算约 16.2 分钟；完整流程还包括监督预训练、CPU 采样与隔离检查、完整验证集推理、搜索验证和保存，实际总耗时应以训练 `summary.json` 为准。PyTorch 分配量不包含所有 CUDA 驱动与桌面开销。

## 从原始数据复现

在项目根目录运行。启动脚本复用现有 Python 环境；真实图导入需要 `pyarrow`，训练与推理需要 NumPy 和 PyTorch。原始官方文件已下载时直接导入，不需要重复下载。

```powershell
Set-Location D:\MaleCNS
.\scripts\run.ps1 doctor
.\scripts\run.ps1 import-graph --max-nodes 2048 --min-synapses 1 --output data/processed/malecns-2048.npz
.\scripts\run.ps1 inspect-graph --graph data/processed/malecns-2048.npz --ports 128 --internal-steps 12 --output runs/large-graph-2048-ports128.json
.\scripts\run.ps1 build-dataset --depth 5 --max-states 700000 --seed 42 --output data/processed/shallow-depth5.npz
```

已有图与数据可直接复用。BFS 如果超过状态上限，会拒绝写入不完整的精确距离数据。图导入不覆盖旧 256 图，数据生成不覆盖深度 4 文件。

随后运行两个训练阶段：

```powershell
.\scripts\run.ps1 train --config configs/connectome-large-supervised.toml --device cuda
.\scripts\run.ps1 train-value --config configs/connectome-large-value.toml --device cuda
```

训练目录已存在检查点时不会直接覆盖。重复独立训练请使用新的 `--output`；若改变监督输出目录，价值迭代配置中的 `init_checkpoint` 也要指向该次监督训练。当前监督训练不提供完整优化器恢复；已有最佳监督权重可用于开始价值迭代，重新进行监督训练需选择新目录。

价值迭代中断且保存步数尚未达到 12,000 时，从同一输出目录的完整 `last.pt` 恢复：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-large-value.toml --steps 12000 --device cuda --output runs/large-value --resume runs/large-value/last.pt
```

`--steps` 是包含已经完成更新的总预算，不是再追加的次数。例如已完成 4,000 次，恢复到 12,000 次会再执行 8,000 次。恢复要求总预算大于保存的步数，并核对数据、划分、初始化模型、训练协议和固定搜索验证集。不能用 `best.pt`、`best-search.pt` 或导出的推理模型恢复；它们没有完整训练状态。

精确浅层测试必须使用本次 depth 5 数据，不能沿用旧 depth 4 文件：

```powershell
.\scripts\run.ps1 evaluate --checkpoint runs/large-value/best-search.pt --dataset data/processed/shallow-depth5.npz --device cuda --output runs/large-value/test-selected-search.json
```

该命令报告浅层测试误差，不自动证明深层求解。选定 `best-search.pt` 后，执行一次固定协议的求解验收：

```powershell
.\scripts\run.ps1 evaluate-search --checkpoint runs/large-value/best-search.pt --dataset data/processed/shallow-depth5.npz --validation-manifest runs/large-value/manifest.json --depths 10 12 14 --samples-per-depth 5 --seed 4210 --max-seconds 15 --max-expansions 100000 --heuristic-weight 5.0 --expansion-batch-size 32 --device cuda --output runs/large-search-acceptance.json
```

`--validation-manifest` 用于核对训练协议及固定验证集的来源指纹，并排除其父状态与后继群；省略它便不能执行这部分排除。报告逐例保存打乱、状态指纹、是否成功、解步数、扩展数及耗时，并检查所有成功路径回放至复原态。旁边的 `runs/large-search-acceptance.suite.json` 保存本次生成的状态集合。验收预算与大型页面默认值一致，但验收仅覆盖该次生成的有限状态，仍未审计全部在线 Bellman 采样历史，不能保证任意打乱的成功率。

## 导出并重启正式项目

正式训练与求解验证完成后，再导出被选中的 `best-search.pt`。下面使用独立的大模型文件名，保留原 `models/malecns-cube.pt` 及旧训练权重：

```powershell
.\scripts\run.ps1 export-model --checkpoint runs/large-value/best-search.pt --output models/malecns-cube-large.pt --force
.\scripts\start.ps1 -Device cuda
```

本工作区已导出同名大模型，因此重复导出命令带 `--force`；首次导出到不存在的路径可以省略。导出同时生成 `models/malecns-cube-large.json` 模型卡，包含真实图和原始数据指纹、架构、参数及可用验证信息。推理文件不包含优化器恢复状态。

若旧服务仍运行，先在其终端按 `Ctrl+C`，再重新启动。页面地址仍为 <http://127.0.0.1:8765/>；刷新页面并核对模型信息显示 **2,048 节点、141,849 条连接**。服务只在启动时加载模型，修改权重文件或刷新浏览器不会让旧进程自动更换网络。未指定 `-Checkpoint` 时默认首先查找 `models/malecns-cube-large.pt`，不存在才回退至原 `models/malecns-cube.pt` 与历史真实模型，因此大模型导出后可以直接使用普通启动命令。需要明确回退时使用 `.\scripts\start.ps1 -Checkpoint models/malecns-cube.pt`。

## 正式运行结果记录

已完成的训练结果来自 `runs/large-supervised/summary.json`、`runs/large-value/summary.json` 与相应 `metrics.jsonl`。求解验收来自 `runs/large-search-acceptance.json`，浅层测试来自 `runs/large-value/test-selected-search.json`，部署信息来自 `models/malecns-cube-large.json`。

| 项目 | 状态 |
|---|---|
| 监督预训练完成轮数、耗时与显存 | 30 轮；904.035 秒；PyTorch 分配显存峰值 215.560 MiB |
| 最佳监督模型轮数、验证 MAE | 第 30 轮；0.07324311137；仅为浅层验证误差 |
| 价值迭代完成步数、耗时与显存 | 12,000 次；1,312.365 秒；PyTorch 分配显存峰值 148.886 MiB |
| 最佳浅层模型步数、验证 MAE | 第 0 步监督初始化；0.07324311137；价值更新没有降低此指标 |
| 最佳搜索模型步数、精确浅层验证 MAE | 第 10,000 步；0.44193512201 |
| 最佳搜索模型固定验证结果 | 5 / 8；生成长度 8、10、12、14 分别为 2/2、2/2、1/2、0/2；3 秒 / 20,000 次扩展 |
| 所选搜索模型浅层测试 | 62,165 个状态；MAE 0.44174152613、RMSE 0.58598053455 |
| 独立于检查点选择的求解验收 | 8 / 15；8 条成功路径均 `replay_verified = true`，7 次失败均耗尽时间预算 |
| 部署导出与服务加载 | 推理权重 7,483,731 字节；普通启动命令优先加载大型 CUDA 模型，2,048 节点 / 141,849 边 / 444,570 参数 |
| 浏览器交互验收 | 验收中的 14 步样本已在默认预算下找到 21 步解，用时 13.553 秒，扩展 30,899 个状态；自动播放完成 21/21，显示魔方已复原，浏览器无错误或警告 |

两阶段合计 2,216.400 秒，约 36.94 分钟，未计入最终验收和部署时间。**训练实际完成 12,000 次更新，最终选取第 10,000 步的检查点，并不表示只训练了 10,000 步。** 浅层 MAE 最佳权重仍为监督初始化；它与按搜索成功表现选择的权重不同，不应把 0.0732431 与部署模型的搜索结果合并为同一模型成绩。固定 8 状态验证用于选择检查点，其 5/8 结果不是独立验收成功率。

扩容代码的全套 90 项自动测试通过；大型页面默认扩展预算改为 100,000 后，13 项应用测试再次通过。它们验证代码与接口行为，不替代深层求解结果。

最终求解验收按生成长度分组如下，预算与大型页面默认设置一致：

| 生成打乱步数 | 成功 / 样本数 |
|---:|---:|
| 10 | 3 / 5 |
| 12 | 4 / 5 |
| 14 | 1 / 5 |
| 总计 | 8 / 15 |

每组仅 5 个状态，样本很少。12 步组比 10 步组成功更多不能说明更深打乱更容易；状态的实际最短距离未知，个例难度也不同。本次记录说明扩大模型能够在规定预算内求解部分十步以上生成的状态，尚未稳定解决该范围的全部状态。完整动作、失败原因和回放校验见 [最终求解报告](../runs/large-search-acceptance.json)，固定状态集合见 [验收状态](../runs/large-search-acceptance.suite.json)。

部署与保留权重的 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `models/malecns-cube-large.pt` | `f162698c28be9e5e6bdafd76036f4cbd6334bef32f5e620cfe3e90827dcc5202` |
| 源 `runs/large-value/best-search.pt` | `a9672a66604300a40b29344f3316ec3fc3172450b2e2150e0df814881552621c` |
| 保留 `models/malecns-cube.pt` | `a5d412e52009d88fe0a5bdbd491498024a1363cb4de7053ac7fd3c6568cc6076`，与原文件一致 |

监督记录位于 `runs/large-supervised`，价值迭代记录位于 `runs/large-value`。`manifest.json` 记录协议，`metrics.jsonl` 记录过程，完成后生成 `summary.json`。评估和部署应记录实际使用的检查点，避免把不同选择规则产生的权重混在同一结果中。浏览器案例从独立验收的成功样本中选取用于界面回归，不增加验收样本数；[页面截图](../runs/large-model-preview.png) 与 [完成审计](../runs/large-training-checks.json) 保存了核验结果。
