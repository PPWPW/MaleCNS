# 课程项目训练指南与原 256 节点记录

训练流程是浅层精确距离监督预训练，再用带目标网络与精确锚点的 Bellman 价值迭代微调。本次扩大到真实 MaleCNS v1.0 的 **2,048 节点、141,849 条连接，444,570 个可训练参数**，128 个输入/输出端口、12 次内部更新、512 单元输入/输出隐藏层。图使用稠密存储计算，未连接位置仍固定为零且不训练，真实拓扑与符号不变。

**本次大型训练已完成：监督 30 轮、904.035 秒、显存峰值 215.560 MiB；价值迭代 12,000 次、1,312.365 秒、显存峰值 148.886 MiB，合计约 36.94 分钟。** 浅层 `best.pt` 仍为第 0 步监督初始化，验证 MAE 0.07324311137；已部署的 `best-search.pt` 来自第 10,000 步，浅层验证 MAE 0.44193512201，固定搜索验证 5/8。不能把监督初始化的低误差写成部署模型成绩，选取第 10,000 步也不表示训练只完成 10,000 步。最终另行求解验收成功 8/15，所选搜索权重的浅层测试 MAE 0.44174152613、RMSE 0.58598053455。完整复现与结果表见 [扩容训练说明](LARGE_MODEL.md)，操作与交付见 [正式项目说明](PROJECT.md)，无需新增算法对照。

本次使用 `data/processed/shallow-depth5.npz`，共 621,649 个唯一状态；训练 / 验证 / 测试为 497,319 / 62,165 / 62,165。配置为 `configs/connectome-large-supervised.toml` 与 `configs/connectome-large-value.toml`。固定 seed 4206 的 8 个深层状态（生成长度 8、10、12、14 各 2）用于选择 `best-search.pt`，预算 3 秒 / 20,000 扩展、权重 5.0、批量扩展 32；浅层 MAE 最佳权重另存 `best.pt`，恢复使用 `last.pt`。

最终使用 `evaluate-search`、seed 4210、生成长度 10、12、14 各 5 个状态验收，预算 15 秒 / 100,000 扩展、权重 5.0、批量扩展 32，并传入 `--validation-manifest runs/large-value/manifest.json`。结果为 3/5、4/5、1/5，总计 8/15，所有成功路径通过复原校验，7 次失败均超时。每组样本很少，不能因 12 步组比 10 步组成功更多便推断更深更容易。验收状态及后继排除完整精确数据集和固定验证集的父状态/后继群，但无法保证与训练期间所有在线 Bellman 样本都不重叠。生成打乱长度不是最短距离标签，验收不参与检查点选择。

大模型已导出为 `models/malecns-cube-large.pt`，大小 7,483,731 字节，普通 `.\scripts\start.ps1` 已实际优先加载它并以 CUDA 重启服务；原 `models/malecns-cube.pt` 保留回退，文件指纹未变。大型服务默认权重 5.0、批量扩展 32、15 秒 / 100,000 次扩展，与最终求解验收预算一致；原小模型保持权重 1.5 / 单状态扩展与 15 秒 / 20,000 次扩展。以后更新导出文件后仍需重启服务才能加载新权重。

下面各节保留原 **256 节点、4,240 条连接、depth 4** 的训练命令与已完成结果，供解释历史工作；其资源数字与成绩不属于大型模型。新训练请按 [扩容训练说明](LARGE_MODEL.md) 使用 `connectome-large-*` 配置与 depth 5 数据。

## 1. 检查环境与数据

在 PowerShell 中执行：

```powershell
Set-Location D:\MaleCNS
.\scripts\run.ps1 doctor
.\scripts\run.ps1 test
```

启动脚本复用现有 Python 环境；`--device auto` 默认选择可用 GPU，也可明确使用 `--device cpu` 或 `--device cuda`。

本工作区已有真实子图 `data/processed/malecns-256.npz` 和深度 4 数据 `data/processed/shallow-depth4.npz`。如果缺少浅层数据，用下面的命令生成：

```powershell
.\scripts\run.ps1 build-dataset --depth 4 --seed 42 --max-states 100000 --output data/processed/shallow-depth4.npz
```

数据包含 46,741 个不重复状态：训练 37,393、验证 4,674、测试 4,674。标签由 BFS 得到，是 **18 动作面转动距离（HTM）**：六面的顺转、逆转、半转都算一步。复原态只在训练集。不要用随机打乱长度代替最短距离，也不要为了增加样本直接把 BFS 深度提高到 10；完整枚举的状态数会迅速增长。

## 2. 监督预训练

```powershell
.\scripts\run.ps1 train --config configs/connectome-supervised.toml
```

默认使用深度 4 数据、256 节点真实图、40 轮、batch 256，结果写入 `runs/course-supervised`。损失是预测距离与精确距离的 MSE，按验证 MAE 选择 `best.pt`。

输出目录已有检查点时不会直接覆盖。重复实验可使用新目录：

```powershell
.\scripts\run.ps1 train --config configs/connectome-supervised.toml --epochs 40 --device cuda --output runs/course-supervised-repeat
```

本阶段暂不支持监督训练断点续训；中断后重新训练请使用新目录。价值迭代配置默认读取 `runs/course-supervised/best.pt`，若预训练改用了其他目录，要同步修改价值迭代配置中的初始化权重路径。

## 3. Bellman 价值迭代

先确认预训练的 `best.pt` 已生成，再执行：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-value.toml
```

默认配置如下：

| 参数 | 默认值 | 用途 |
|---|---:|---|
| 总更新次数 | 10,000 | 按梯度更新次数计预算 |
| batch | 256 | 精确锚点与 Bellman 样本的混合批次 |
| anchor_fraction | 0.25 | 保留浅层精确监督信号 |
| learning_rate | 0.0001 | 微调学习率 |
| target_update_interval | 100 | 每 100 次更新同步目标网络 |
| eval_interval | 100 | 每 100 次更新进行验证并保存恢复状态 |
| 目标推理分块 | 256 | 避免一次处理所有后继占用过多显存 |
| 随机打乱长度上限 | 4 → 12 | 每 1,000 次更新提高 1，达到 12 后保持 |
| 输出目录 | runs/course-value | 日志及模型保存位置 |

在线模型为 `hθ`，目标网络为 `h_target`。每个合法状态的训练目标为：

```text
y(s) = 0                              如果 s 是复原态
y(s) = 1 + min[a ∈ 18 个动作] h_target(T(s, a))   其他状态
```

后继中的复原态估值也显式覆写为 0，保证一步状态的 Bellman 目标为 1。目标网络在无梯度模式下推理，只在规定间隔复制在线模型参数。精确锚点只取训练集，每批显式加入复原态；混合批次使用 MSE，梯度范数裁剪为 1。

随机打乱用于**采样状态**，不用于给状态标注精确距离。采样器同时检查父状态及其全部 18 个后继，排除浅层验证/测试集状态。此过滤会改变实际采样分布；打乱长度上限 12 也不意味着样本的最短距离达到 12，或模型能稳定求解该深度。

建议先用短预算验证本机流程，再启动正式实验：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-value.toml --steps 100 --device cuda --output runs/course-value-smoke
```

## 4. 恢复与延长训练

从短实验的保存点继续到总计 200 次更新：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-value.toml --steps 200 --device cuda --output runs/course-value-smoke --resume runs/course-value-smoke/last.pt
```

正式实验中断后，继续到总计 10,000 次更新：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-value.toml --steps 10000 --output runs/course-value --resume runs/course-value/last.pt
```

`--steps` 表示**整个实验的总更新预算**，不是本次追加次数。可以将总预算提高到 20,000：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-value.toml --steps 20000 --output runs/course-value --resume runs/course-value/last.pt
```

`last.pt` 在验证保存点包含在线网络、目标网络、Adam 状态、NumPy/Torch 随机状态、更新次数及当时的最优检查点快照。恢复必须使用同一输出目录与相同训练协议；允许增加总预算、调整设备和 CPU 线程数。数据、划分、模型和固定训练参数的变化应另开实验。

程序从最近保存点恢复，截断该保存点之后的前进日志，并恢复该保存点对应的最优模型，避免保留未提交的后续 `best.pt`。中断可能丢失最近一次保存之后的更新。跨设备运行的浮点计算可能不同；保存随机状态不保证 CPU 与 GPU 结果逐位一致。

`best.pt` 用于推理和评估，`last.pt` 用于恢复。初始监督模型作为第 0 步候选参与验证选择，所以微调后的 `best.pt` **可能仍是初始监督模型**；应结合日志中的最优步数判断是否取得验证改善。

## 5. 查看结果与评估

每个实验目录保留：

- `manifest.json`：配置、数据指纹、图来源及实验协议。
- `metrics.jsonl`：训练与验证记录；价值迭代记录按更新步数排列。
- `summary.json`：运行摘要与最优验证结果。
- `best.pt`：按验证 MAE 选择的模型。
- `last.pt`：价值迭代的恢复状态。

需要记录待交付模型的浅层误差时，显式指定训练使用的深度 4 数据：

```powershell
.\scripts\run.ps1 evaluate --checkpoint runs/course-value/best.pt --dataset data/processed/shallow-depth4.npz --device auto --output runs/course-value/test-evaluation.json
```

这里必须显式指定 **depth4** 数据；命令的旧默认数据路径是 depth3。检查点记录数据及划分指纹，使用不同数据或不同划分会被拒绝。验证集用于选模型，测试集用于最终报告，不要反复根据测试结果调参。

需要测量有限预算下的浅层复原能力时：

```powershell
.\scripts\run.ps1 evaluate --checkpoint runs/course-value/best.pt --dataset data/processed/shallow-depth4.npz --solver-samples 12 --max-expansions 5000 --max-seconds 3 --output runs/course-value/search-evaluation.json
```

单个状态的求解与回放：

```powershell
.\scripts\run.ps1 solve --scramble "R U F L" --checkpoint runs/course-value/best.pt --max-expansions 5000 --max-seconds 3
.\scripts\run.ps1 visualize --scramble "R U F L" --checkpoint runs/course-value/best.pt --output runs/course-value/replay.html --max-expansions 5000 --max-seconds 3
```

搜索使用学习的启发式值，预测距离不保证是下界，因此不能声称路径必然最短。一次验证或浅层演示成功，也不证明充分打乱魔方的复原能力。

## 6. 资源预算与正式应用集成

原 256 节点训练在 RTX 4060 Laptop / 8 GiB 上，40 轮监督实测 **87.62 秒**，PyTorch 分配显存峰值 **25.17 MiB**。Bellman pilot 共完成 2,000 次更新，包含一次从第 200 步恢复，累计 **135.00 秒**，峰值 **25.30 MiB**。按原短训耗时线性估算，10,000 次更新约 11 分钟，建议预留 **15～30 分钟**；后续采样课程、严格过滤、设备负载和验证/保存开销可能改变速度。这是原小子图的计算预算，不是大型网络预算或收敛时间保证。

建议 16～32 GB 内存，项目预留 5～10 GB 硬盘空间。已有原始连接组约 1.1 GB，当前图与权重文件很小。PyTorch 分配显存的记录不包含 CUDA 驱动等额外占用。更深 BFS 或更大搜索队列可能先耗尽内存，而完整 MaleCNS 网络需要另做资源评估。

已有训练记录与对照材料保留，本阶段不新增对照实验。正式项目已经把训练模型接入本地交互应用：

1. 本地服务加载真实图最佳模型，根据页面已执行的合法动作重建当前魔方状态，再进行估值与搜索；动作记录不用于逆序生成解。
2. 三维页面提供搜索进度/取消、预算失败提示与成功解动画回放。
3. 交付包含独立推理权重、模型卡、一键启动脚本和 JSON 导入/导出。
4. 训练结果与应用验收记录区分浅层误差、单例成功和未验证的深层泛化。

需要明确回退原小模型时，导出 pilot 最佳模型并指定其路径启动：

```powershell
.\scripts\run.ps1 export-model --checkpoint runs/course-value-pilot/best.pt --output models/malecns-cube.pt --force
.\scripts\start.ps1 -Checkpoint models/malecns-cube.pt
```

后续训练得到新模型时，改用对应的 `best.pt` 导出。独立权重包括真实子图与推理参数，不依赖原始约 1.1 GB 的连接表；`models/malecns-cube.json` 模型卡记录原数据指纹、来源、规模与可用验证指标。服务启动时加载模型一次，更新交付文件后需重启服务。

部署权重在本工作区已经存在，因此更新命令带 `--force`；该选项仅用于覆盖目标权重与模型卡。首次导出到不存在的目标可以省略，不传时已有产物会被拒绝覆盖。

在线默认优先查找 `models/malecns-cube-large.pt`；不存在才回退 `models/malecns-cube.pt`，再依次查找原正式价值迭代、pilot、监督和历史真实图模型。也可明确指定旧 pilot：

```powershell
.\scripts\run.ps1 app --checkpoint runs/course-value-pilot/best.pt --device auto --port 8765
```

页面默认随机打乱 4 步，原小模型默认 15 秒、20,000 次扩展、权重 1.5；大型模型默认 15 秒、100,000 次扩展、权重 5.0。在线上限为 60 秒和 200,000 次扩展。这些预算限制应用资源，不是充分打乱状态的成功保证。

## 7. 原 256 节点实际验证记录（2026-10-12）

训练模块阶段完成监督预训练和 **2,000 步**价值迭代 pilot，尚未完成默认 10,000 步预算。结果保存在 `runs/course-supervised` 与 `runs/course-value-pilot`。当时 `scripts/run.ps1 test` 的 **40 项测试全部通过**；正式应用集成后的全套测试为 **57 项通过**。

监督模型在第 39 轮取得最佳验证 MAE **0.3178847**。Bellman pilot 先运行 200 步，再从 `last.pt` 恢复到总计 2,000 步，实际跨过第 1,000 步的采样上限 4 → 5 变化。严格过滤拒绝了较多候选，但训练与恢复流程均成功运行。

价值迭代最佳验证模型出现在第 **100 步**，验证 MAE **0.3099937**；第 2,000 步的验证 MAE 为 **0.5656859**，出现退化。程序按验证 MAE 保留最佳模型，这次结果不能解释为更新越多越好，也未证明深层搜索收益。

在同一批 4,674 个浅层测试状态上的结果如下，测试集未用于调参或选择检查点：

| 模型 | 测试 MAE | 测试 RMSE |
|---|---:|---:|
| 监督预训练 best（第 39 轮） | 0.3132857 | 0.4637612 |
| Bellman best（第 100 步） | 0.3058469 | 0.4336792 |
| Bellman last（第 2,000 步） | 0.5554091 | 0.6707008 |

真实图的连接索引与连接符号均保持一致；`edge_logscale` 的参数绝对变化总量为 **87.9785**，确认真实稀疏网络中的可训练参数实际得到更新。单例 `R U F L` 使用 pilot best，得到 `L' F' U' R'`，扩展 4 个状态，执行动作后确认复原；此单例仅用于检查训练模型与搜索的兼容性。

检查细节见 `runs/course-training-checks.json`；耗时、显存和最优验证信息见两个运行目录的 `summary.json`，训练曲线原始记录见各自 `metrics.jsonl`。可独立重测 pilot 最佳模型：

```powershell
.\scripts\run.ps1 evaluate --checkpoint runs/course-value-pilot/best.pt --dataset data/processed/shallow-depth4.npz --device auto --output runs/course-value-pilot/test-evaluation.json
```

如果需要继续当前 pilot 到总计 10,000 步，使用同一输出目录：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-value.toml --steps 10000 --output runs/course-value-pilot --resume runs/course-value-pilot/last.pt
```

继续旧训练会保留验证集选择最优模型的规则，但不保证超过已有最佳值。原正式应用曾使用 pilot best 导出的 219,619 字节推理模型，验证 MAE 为 **0.3099936544895172**。真实 CUDA 页面完成四步 `L' D R2 B2` → `B2 R2 D' L` 的求解与自动回放验收：扩展 4 个状态、生成 64 个状态、约 0.26 秒，到达复原态。此记录作为历史保留，应用验收范围见 [正式项目说明](PROJECT.md)，本阶段不追加对照训练。
