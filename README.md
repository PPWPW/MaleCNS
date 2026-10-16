# MaleCNS Cube

《机器学习实践》课程项目：使用真实 MaleCNS 连接组约束网络学习三阶魔方的距离估值，再通过有预算限制的搜索生成复原动作。正式入口是本地交互页面，可以手动转动、随机打乱、提交当前状态、查看求解进度并回放复原过程。

当前部署采用 **MaleCNS v1.0 的 2,048 节点、141,849 条连接真实子图，444,570 个可训练参数**，不是完整连接组。网络固定内部拓扑与连接符号，训练连接强度、节点参数及输入/输出映射。30 轮深度 5 监督预训练与 12,000 次价值迭代已完成，最终求解验收成功 **8/15**；原 256 节点部署权重保留回退。模型提供搜索启发式，不保证估值是距离下界、解一定最短或任意打乱都能在预算内复原。

后续 **4,096 节点、396,317 条真实连接、1,001,630 参数**的 60,000 次价值迭代也已完成，耗时约 4 小时 50 分钟。固定单向搜索验证最高 **8/24**，最佳权重来自第 5,000 步；尚未完成 XL 独立验收或导出部署，因此默认可加载的权重仍是 2048 模型。结果与下一轮方案见 [4096 训练分析](docs/XL_RESULTS_AND_PLAN.md)，复现协议见 [XL 训练说明](docs/XL_TRAINING.md)。

## 启动正式项目

大型模型已导出。在 PowerShell 中执行以下命令即可启动本地服务并默认加载；用户不需要重新进行算法对照：

```powershell
Set-Location D:\MaleCNS
.\scripts\start.ps1
```

浏览器打开 <http://127.0.0.1:8765>。保持终端运行，按 `Ctrl+C` 停止服务。服务器只监听本机，复用 Python 标准库、NumPy 和 PyTorch，不需要额外 Web 框架或 CDN。

页面支持三维转动与视角控制、随机打乱、当前状态在线求解、异步进度与取消、成功解动画回放，以及 JSON 导入/导出。默认随机打乱 4 步；大型模型默认搜索预算为 15 秒、100,000 次状态扩展、启发式权重 5.0、批量扩展 32；原小模型保留 15 秒、20,000 次扩展和权重 1.5。页面可在允许范围内调整预算，并显示实际加载模型的参数量。

页面发送从复原态到当前状态的合法动作记录，服务据此重建魔方状态，再用网络估值与搜索生成解。动作记录只用于重建输入；在线模型求解不采用逆序记录。JSON 保存 `scramble`、`moves` 和 `metadata`，通过合法动作恢复打乱与回放，不支持任意涂色输入。

启动时默认按以下顺序查找真实图检查点：

1. `models/malecns-cube-xl.pt`：4096 节点候选交付路径，尚未导出。
2. `models/malecns-cube-large.pt`：已导出的 2048 节点推理模型，当前默认可加载权重。
3. `models/malecns-cube.pt`：保留的 256 节点推理模型。
4. `runs/course-value/best.pt`：原小模型正式价值迭代结果。
5. `runs/course-value-pilot/best.pt`：原小模型价值迭代最佳模型。
6. `runs/course-supervised/best.pt`：原小模型监督结果。
7. `runs/real-benchmark/real-seed42/best.pt`：历史真实图模型。

正式页面拒绝合成图和 MLP 模型。原 256 节点 pilot 最佳权重来自第 100 步价值迭代，浅层测试 MAE 为 0.3058469；这是保留的历史结果，不代表新大型模型或深层求解能力。

可明确指定模型、设备或端口：

```powershell
.\scripts\run.ps1 app --checkpoint models/malecns-cube-large.pt --device auto --port 8765
.\scripts\run.ps1 app --device cpu --port 8766 --no-open
```

完整操作、交付方法和故障处理见 [正式项目说明](docs/PROJECT.md)。

## 导出模型并交付

```powershell
.\scripts\run.ps1 export-model --checkpoint runs/large-value/best-search.pt --output models/malecns-cube-large.pt --force
.\scripts\start.ps1
```

上述命令重新导出本次已训练与验收的模型。导出文件包含推理所需的真实子图、模型配置和权重，旁边的 `models/malecns-cube-large.json` 是模型卡，记录模型来源、原始数据指纹、拓扑与参数规模、训练方式和可用的验证指标。推理交付不需要附带约 1.1 GB 的原始连接组或训练恢复状态。

已导出大型权重 **7,483,731 字节**，保留原小模型 `models/malecns-cube.pt` **219,619 字节**，旧权重指纹未变。本工作区重复导出需要 `--force`；首次导出到不存在的目标可以省略，不传时已有文件会被拒绝覆盖。

同学运行时需要项目源码、启动脚本、推理模型与模型卡，以及 Python 3.11 或更新版本、NumPy、PyTorch。已验证开发环境为 Python 3.12.14、PyTorch 2.11.0+cu128、RTX 4060 Laptop / 8 GiB。启动脚本不会安装或修改共享 conda 环境；解释器选择及独立环境安装见 [正式项目说明](docs/PROJECT.md)。

## 训练与更新模型

训练流程是浅层精确距离监督预训练，加带目标网络和精确锚点的 Bellman 价值迭代：

```powershell
.\scripts\run.ps1 train --config configs/connectome-large-supervised.toml
.\scripts\run.ps1 train-value --config configs/connectome-large-value.toml
.\scripts\run.ps1 export-model --checkpoint runs/large-value/best-search.pt --output models/malecns-cube-large.pt --force
```

已存在检查点的训练目录不会直接覆盖；重复训练请使用新的 `--output`，或按指南恢复价值迭代。更新交付文件后重新启动页面，服务才会加载新模型。训练协议、恢复命令、资源预算与实际结果见 [训练指南](docs/TRAINING.md)。本次 2,048 节点模型、深度 5 数据与深层价值训练见 [扩容训练说明](docs/LARGE_MODEL.md)。

本次数据由 BFS 从复原态枚举至深度 5，共 621,649 个不重复状态，训练 497,319、验证 62,165、测试 62,165；复原态只在训练集。采用 18 动作面转动距离（HTM）：六面的顺转、逆转、半转均记一步。随机打乱长度只控制 Bellman 样本的生成难度，不作为精确距离标签。生成器超出状态数上限时拒绝写入不完整的“精确”数据。

检查点记录图来源和数据划分指纹；在不同划分上评估会被拒绝。两阶段训练合计约 36.94 分钟。大型 `best.pt` 按浅层验证 MAE 选取，本次仍是第 0 步监督初始化，MAE 0.0732431；实际部署的 `best-search.pt` 是第 10,000 步，浅层验证 MAE 0.4419351、测试 MAE 0.4417415，固定深层验证 5/8。实际训练完成 12,000 次更新。最终 seed 4210 求解验收成功 8/15：生成 10、12、14 步各为 3/5、4/5、1/5，成功路径全部通过复原校验，7 次失败均超时。每组仅 5 例，不能据此推断更深更容易或任意打乱成功率；验收排除精确数据与固定验证状态群，但无法保证与全部在线 Bellman 样本不重叠。详见 [扩容结果](docs/LARGE_MODEL.md)。旧训练记录保留在 `runs/course-training-checks.json`。

原 256 节点正式应用集成后，57 项自动测试通过。真实 CUDA 页面已验证 `L' D R2 B2` 的求解，返回 `B2 R2 D' L`，扩展 4 个状态、生成 64 个状态、耗时约 0.26 秒，并自动回放至复原态。这是历史单例验收，记录详见 [正式项目说明](docs/PROJECT.md)。

## 命令行与离线回放

保留的原小模型可用下面命令复现四步求解与离线导出。大型模型的固定批量求解验收使用 `evaluate-search`，命令见 [扩容训练说明](docs/LARGE_MODEL.md)：

```powershell
.\scripts\run.ps1 solve --scramble "R U F L" --checkpoint models/malecns-cube.pt --max-expansions 20000 --max-seconds 15 --heuristic-weight 1.5
.\scripts\run.ps1 visualize --scramble "R U F L" --checkpoint models/malecns-cube.pt --output runs/cube-replay.html --max-expansions 20000 --max-seconds 15
```

`visualize` 导出独立离线 HTML，支持动作播放、暂停、单步、重播、时间线、撤销、重置和六面展开图。暂停会完成当前面转动后停下。按 U/R/F/D/L/B 转动对应面，按住 Shift 逆转；手动回退依据已知动作历史。此离线文件不连接在线模型，在线求解请使用 `app`。

```powershell
.\scripts\run.ps1 visualize
.\scripts\run.ps1 visualize --scramble "R U F" --moves "F' U' R'" --no-open
```

页面状态顺序与训练环境一致：U/R/F/D/L/B，每面按行排列，共 54 个色号；转动规则来自 `cube.py` 的 `BASIS` 和 `PERMUTATIONS`。离线页面保留 `cubeDemo.loadEpisode()`、`cubeDemo.play()`、`cubeDemo.getState()` 接口与 `cube:move` 事件，便于后续接入。合成图回放显示 `SYNTHETIC DEMO - NOT MaleCNS`；`--moves` 与 `--checkpoint` 不能同时使用。搜索失败或解不能复原时不会导出模型回放。不传 checkpoint 的 `solve` 使用零启发式搜索。

## 真实连接组与建模范围

工作区已下载官方公开数据，无需 neuPrint API token。下载清单位于 `data/raw/download-manifest.json`，保留 URL、大小与 SHA-256；重复下载复用已有文件，未完成文件重新下载，不支持断点续传。

```powershell
.\scripts\run.ps1 download-data
.\scripts\run.ps1 import-graph --max-nodes 2048 --min-synapses 1 --output data/processed/malecns-2048.npz
```

仅下载标注与递质预测可加 `--metadata-only`。原始文件字段为标注 `bodyId/status/superclass`、递质 `body/consensus_nt`、连接 `body_pre/body_post/weight`；支持官方 Feather v2 和同字段 CSV。读取 Feather 需要可选 `pyarrow` 依赖。

导入器按 Arrow 批次扫描，筛选 `status=Traced`、`superclass=cb_intrinsic`，排除无法赋予当前简化符号的递质；按 body ID 排序选取指定数量的节点，提取诱导子图并移除孤立节点。上面命令显式使用最多 2,048 个节点，不改动保留的 256 图。这是确定性选择，不代表适合魔方的生物功能回路。导入器检查字段与规则，不独立认证文件来源。

大型导入扫描 151,856,684 行，得到 2,048 节点、141,849 条连接、1,922,464 个突触接触和 911 个按模型约定取负号的节点。全部节点构成一个强连通分量；128 个输入端口与 128 个输出端口的全部 16,384 个组合，在 12 次内部更新内结构可达。这些诊断只说明可达性。

大型模型输入为 54×6=324 维独热编码，经 512 单元映射至 128 个输入端口，内部迭代 12 次，从 128 个输出端口经 512 单元映射读出非负距离估值。循环矩阵使用稠密存储加速 GPU 运算，但无连接位置固定为零且不训练，真实稀疏拓扑保持不变。连接方向为 `W[post, pre]`，初始幅值按突触数量与目标节点总输入归一化。已有连接的正幅值、节点偏置、时间更新系数及输入/输出映射可训练，不增加内部连接；每个状态的内部活动从零开始。输入端口按出联系总量选取，输出端口按入联系总量选取且与输入端口分离，不声称对应真实视觉或运动输入。

递质符号是受体无关的建模约定：乙酰胆碱为正，GABA/谷氨酸/组胺为负；未知递质与多巴胺等调制递质排除。这不等于每条真实突触的实测作用。模型未模拟脉冲、受体动力学、电突触、复杂神经调制或生物局部学习规则，训练的是模拟网络参数。

数据来自 [MaleCNS 官方下载页](https://male-cns.janelia.org/download/)，采用 CC-BY；发布项目时保留原数据引用和署名。

## 历史研究材料与可选工具

这些材料保留已有工作，不是正式应用启动的前置任务，本阶段不新增对照实验。

- [魔方机器学习调研](docs/RUBIK_ML_RESEARCH.md)与 [BibTeX 文献](docs/rubik_ml_references.bib)。
- [初始验证](docs/INITIAL_CHECKS.md)、[真实图实验说明](docs/REAL_EXPERIMENTS.md)、[历史实验设计](docs/EXPERIMENTS.md)。
- [已完成的多种子报告](runs/real-benchmark/REPORT.md)：深度 4、三个种子，共 12 次训练；逐组结果在同目录 `comparison.json`。

历史 `benchmark` 比较真实图、冻结图、保持入出度的重连图和参数量近似匹配的 MLP，共享数据划分、端口、批次、更新次数及搜索预算。搜索状态按精确距离从测试集抽取，重复使用不增加独立样本数；结果包含逐层误差、时间、显存、延迟和失败记录。冻结配置只训练输入/输出映射。重连保留节点、符号、入出度、边数与源节点接触总量，不保留目标节点加权输入总量。原有演示配置的 MLP 参数量不同，不能据此宣称真实拓扑优势。工具命令仍保留，详见历史文档。

## 目录

- `src/malecns_cube`：魔方规则、图导入、模型、训练、搜索、在线服务、界面与 CLI。
- `scripts/start.ps1`：正式应用入口；`scripts/run.ps1`：所有项目命令。
- `models`：独立推理模型与模型卡。
- `configs`：监督与价值迭代配置，及保留的历史研究配置。
- `data/raw`：原始连接组；`data/processed`：精确训练数据与真实子图；`data/demo`：历史合成图。
- `runs`：训练权重、恢复状态、日志、评估与验证记录。
- `tests`：规则、精确距离、图约束、梯度、状态隔离、检查点与集成验证。
- `docs/PROJECT.md`：正式项目使用与交付；`docs/TRAINING.md`：训练指南。

环境检查和自动验证：

```powershell
.\scripts\run.ps1 doctor
.\scripts\run.ps1 test
```

PowerShell 限制脚本运行时，可以在单次子进程使用 `powershell -NoProfile -ExecutionPolicy Bypass -File D:\MaleCNS\scripts\start.ps1`，不会修改持久执行策略。
