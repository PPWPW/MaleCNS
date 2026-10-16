# 正式项目说明

## 项目目标与当前范围

本项目面向《机器学习实践》课程，完成“真实连接组约束神经网络学习魔方距离估值 → 搜索生成复原动作 → 交互页面展示”的完整流程。用户可以手动转动或随机打乱三阶魔方，把当前状态提交给本地模型，并观看搜索结果与复原动画。

本次扩容采用 MaleCNS v1.0 的 **2,048 节点、141,849 条连接真实子图，444,570 个可训练参数**。内部拓扑与连接符号固定，训练已有连接幅值、节点偏置、更新系数及输入/输出映射。循环矩阵使用稠密存储以加速 GPU 运算，未连接位置仍固定为零且不训练。它不是完整果蝇神经网络，也不是生物局部学习模拟。模型只输出状态到复原态的距离估值，完整解由带预算的加权 A* 搜索生成。

大型训练已完成 30 轮监督预训练与 12,000 次 Bellman 价值迭代，累计约 36.94 分钟。部署模型来自固定验证选出的第 10,000 步，精确浅层验证 MAE 0.4419351、测试 MAE 0.4417415。固定验证成功 5/8，最终另行求解验收成功 8/15，成功路径全部通过复原校验；两组数字用途不同。模型已导出并以 CUDA 重启服务。监督初始化的 MAE 0.0732431 属于另一份浅层最佳权重，不是部署误差。原 256 节点权重与历史记录保留，本阶段不新增对照实验，完整协议见 [扩容训练说明](LARGE_MODEL.md)。

## 模块与数据流程

| 模块 | 文件/目录 | 作用 |
|---|---|---|
| 魔方环境 | `cube.py` | 54 色块状态、18 种动作、后继与复原校验 |
| 真实连接组 | `graph.py`、`data/processed` | 导入节点、连接、符号及来源指纹 |
| 网络 | `models.py` | 324 维输入、512 单元映射、128 输入/输出端口、12 次内部更新、标量估值 |
| 两阶段训练与验收 | `train.py`、`value_iteration.py`、`search_validation.py`、`evaluate_search.py` | 精确距离监督、目标网络与锚点 Bellman 微调、固定搜索验证选择、最终求解验收 |
| 搜索 | `search.py` | 按神经估值安排扩展、限制时间/扩展数、校验返回路径 |
| 应用与交付 | CLI、在线服务、页面、`scripts`、`models` | 模型加载、状态提交、进度与取消、动画、独立权重导出 |

训练时：官方连接组 → 真实子图；复原态 BFS → 精确距离数据；监督训练 → Bellman 微调 → 固定深层搜索验证选取 `best-search.pt` → 独立于选择的求解验收 → 导出推理模型。浅层 MAE 最佳模型另存 `best.pt`，完整恢复状态存 `last.pt`，三个文件用途不同。

使用时：页面已执行的合法动作记录 → 服务重建当前魔方状态 → 网络估值与搜索 → 解与统计 → 页面动画。动作记录用于重建输入，不用于逆序生成解。服务启动时加载模型一次，不在每次求解时重新读取连接组或重新训练。原始约 1.1 GB 的连接组不参与在线推理。

## 启动

本工作区已完成大型训练、求解验收与导出，在 PowerShell 中启动：

```powershell
Set-Location D:\MaleCNS
.\scripts\start.ps1
```

默认打开 <http://127.0.0.1:8765>，服务只监听 `127.0.0.1`。终端保持运行，结束时按 `Ctrl+C`。本地页面不需要联网读取 CDN，也不需要安装 Flask、FastAPI 等 Web 框架。

可用完整 CLI 指定设备、模型与端口：

```powershell
.\scripts\run.ps1 app --checkpoint models/malecns-cube-large.pt --device auto --port 8765
.\scripts\run.ps1 app --checkpoint runs/course-value-pilot/best.pt --device cpu --port 8766 --no-open
```

`--device auto` 自动选择可用 GPU，否则使用 CPU；明确选择 `cuda` 时需可用的 CUDA PyTorch。`--no-open` 保留服务运行，手动打开终端打印的地址。

未指定 checkpoint 时首先查找 `models/malecns-cube-large.pt`，不存在才依次回退至 `models/malecns-cube.pt`、`runs/course-value/best.pt`、`runs/course-value-pilot/best.pt`、`runs/course-supervised/best.pt`、`runs/real-benchmark/real-seed42/best.pt`。大模型导出后普通启动命令即可加载；明确回退旧模型时使用 `.\scripts\start.ps1 -Checkpoint models/malecns-cube.pt`。正式应用要求真实 MaleCNS 图模型，合成图或 MLP 会被拒绝。页面展示实际加载的来源、设备、节点与边数，便于核对当前模型。

## 使用与课堂演示

1. 启动页面，查看模型来源和设备，确认加载真实 MaleCNS 子图。
2. 从复原态开始随机打乱 4 步，或用面转动控件手动转动。可拖动视角、调整缩放与动画速度。
3. 提交当前状态求解。页面发送从复原态到当前状态的合法动作记录，服务先重建当前状态，再调用网络估值和搜索。动作记录仅用于重建输入，不通过逆序历史求解。
4. 查看搜索进度、耗时和扩展数；需要中止时取消任务。成功解会自动动画回放，并可再次播放。
5. 导出 JSON 保存打乱动作、后续回放动作和来源/结果信息，之后通过导入恢复初始打乱与回放。文件中的 `scramble`、`moves`、`metadata` 可作为演示记录。
6. 若时间或扩展预算耗尽，页面显示失败原因，不生成未经验证的复原动画。可以在页面允许范围内增加预算，或换用较短打乱演示。

至少 1,024 节点的大型模型默认搜索预算是 **15 秒、100,000 次扩展**，启发式权重 **5.0**、批量扩展 **32**，与本次最终求解验收一致；原小模型保持 **15 秒、20,000 次扩展**、权重 **1.5**、每次扩展 **1** 个状态。大型设置更多依据模型估值排序，以速度为取舍，不保证最短解。页面显示实际模型的参数量，在线允许的预算上限为 **60 秒、200,000 次扩展**。时间预算检查存在粒度，单次估值、线程调度与结果处理可能使实际墙钟时间略超过设定值。失败表示这次预算内未找到解，不能据此判断魔方不可解。

当前状态由合法面转动生成，确保可解。JSON 导入内容是 `scramble`、`moves`、`metadata`；页面检查动作是否合法，再执行动作恢复场景，不支持任意色块数组或涂色输入。导入/导出是本地文件操作，不会发送给外部服务。

课堂演示建议保留默认四步打乱，再展示一次手动转动后的当前状态求解、一次取消或预算耗尽提示，以及一次导出与重新导入。随机打乱次数不是最短距离，演示成功不构成任意深度成功率证明。

## 训练后更新交付模型

大型模型按 [扩容训练说明](LARGE_MODEL.md) 完成训练，选取固定深层验证表现最佳的 `best-search.pt`，并执行最终求解验收后导出：

```powershell
.\scripts\run.ps1 export-model --checkpoint runs/large-value/best-search.pt --output models/malecns-cube-large.pt --force
```

大模型导出后重新启动：

```powershell
.\scripts\start.ps1
```

大型交付产物是 `models/malecns-cube-large.pt` 和 `models/malecns-cube-large.json`，旧 `malecns-cube.pt` 与模型卡保留。权重内包含模型配置、真实图结构及推理参数，模型卡保留来源、原数据指纹、节点/边数、参数量、训练方式与可用验证指标。原始数据、精确训练集、Adam 状态和 `last.pt` 不必随推理交付。它仍使用 PyTorch 检查点格式，只加载自己生成或可信来源的文件。

大型文件已实际导出，大小 7,483,731 字节，因此本工作区重复导出命令带 `--force`。首次导出到不存在的目标可省略；不传时不会覆盖已有文件。该命令不覆盖原小模型路径。

服务加载的是启动时的模型。更新交付文件后先停止旧服务，再重新启动。`best.pt` 是浅层误差选择结果，`best-search.pt` 是固定深层搜索选择结果；`last.pt` 用于训练恢复，不应直接替代最佳模型发布。

## 在另一台电脑运行

至少保留 `src`、`scripts`、`models`、`pyproject.toml` 和相关说明；如需再训练，再附带配置和处理后的数据。Python 最低 3.11，推理依赖 NumPy 与 PyTorch。导入官方 Feather 原始文件才需要可选 `pyarrow`。

在项目根目录创建独立环境并安装推理依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\scripts\run.ps1 doctor
.\scripts\start.ps1
```

PyTorch 的 CPU/CUDA 安装方式按接收者的设备选择。CPU 可以运行本项目；训练资源记录来自开发机 RTX 4060 Laptop / 8 GiB，不能直接当作其他设备的速度保证。

启动器依次使用 `MALECNS_PYTHON`、项目 `.venv`、开发机现有 `D:\conda\envs\lerobot\python.exe`，最后尝试 PATH 中的 `python`。指定已有解释器：

```powershell
$env:MALECNS_PYTHON = "C:\你的环境\python.exe"
.\scripts\start.ps1
```

启动器不会自动修改共享环境。PowerShell 限制脚本执行时，可在单次进程使用：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\MaleCNS\scripts\start.ps1
```

## 常用命令与故障处理

```powershell
.\scripts\run.ps1 doctor
.\scripts\run.ps1 test
```

大型求解验收用 `evaluate-search`，详见 [扩容训练说明](LARGE_MODEL.md)。需要复现历史四步命令行与离线回放时，明确指定旧模型：

```powershell
.\scripts\run.ps1 solve --scramble "R U F L" --checkpoint models/malecns-cube.pt --max-seconds 15 --max-expansions 20000 --heuristic-weight 1.5
.\scripts\run.ps1 visualize --scramble "R U F L" --checkpoint models/malecns-cube.pt --output runs/replay.html
```

| 现象 | 处理 |
|---|---|
| 找不到真实模型 | 从已选定的大型 `best-search.pt` 或保留的旧真实权重导出，或在 `app` 指定真实检查点 |
| 缺少 NumPy/PyTorch | 检查 `doctor` 显示的解释器，在独立环境安装项目依赖或设置 `MALECNS_PYTHON` |
| CUDA 不可用 | 使用 `--device cpu`，或检查当前 PyTorch 与驱动环境 |
| 端口已占用 | 停止旧服务，或用 `app --port 8766`，打开新端口地址 |
| 页面求解无进展/连接失败 | 确认终端服务仍运行；停止后重启，再刷新页面 |
| 模型来源显示不是预期权重 | 显式传 `--checkpoint`；更新文件后重启服务 |
| 超出搜索预算 | 查看失败原因，在允许范围内调大预算或缩短打乱；不把失败当成不可解 |
| 训练目录已存在 | 选新的 `--output`；价值迭代恢复用同目录的 `last.pt` |
| 评估提示数据划分不同 | 大模型明确使用 `data/processed/shallow-depth5.npz`；原小模型用 depth4，保持训练时的数据与划分 |

## 解释范围与提交材料

机器学习部分是连接组约束网络的估值学习，包括精确监督、Bellman 目标、目标网络、采样课程、精确锚点与验证选择。搜索与动画负责把估值转成可观察的求解过程。它不是仅靠已知打乱动作逆序播放；不过搜索使用学习的启发式，不保证路径最短。

正式提交可以包含源码、可复用训练配置、独立推理权重与模型卡、训练日志和实际演示 JSON。报告区分模型估值误差、单次搜索结果与未验证的深层泛化；不将子图称为完整 MaleCNS，也不宣称连接组优于普通网络。独立求解验收排除精确数据与固定搜索验证状态及后继，但无法保证与全部在线 Bellman 样本不重叠；生成打乱步数不是最短距离。历史对照材料保留在 [真实图实验说明](REAL_EXPERIMENTS.md) 和 `runs/real-benchmark`，本阶段无需重做。

## 大型模型验收与部署（2026-10-13）

- 全套 90 项自动测试通过；大型默认扩展上限变更后，13 项应用测试再次通过。
- 已导出 `models/malecns-cube-large.pt` 与模型卡，权重 7,483,731 字节，源模型为 `runs/large-value/best-search.pt` 第 10,000 步；实际价值训练已完成 12,000 次更新。
- 最终验收使用 seed 4210，生成长度 10、12、14 各 5 例，预算 15 秒 / 100,000 次扩展、权重 5.0、批量扩展 32。成功分别为 3/5、4/5、1/5，总计 8/15；8 条成功路径均通过复原校验，7 次失败均为时间预算耗尽。
- 所选搜索模型在 62,165 个精确浅层测试状态上，MAE 0.44174152613、RMSE 0.58598053455。
- 普通 `.\scripts\start.ps1` 未显式指定 checkpoint，已实际优先加载大型模型；服务报告 CUDA、2,048 节点、141,849 条连接、444,570 参数、128 输入/输出端口、12 次内部更新和批量扩展 32。浏览器使用独立验收中成功的 14 步样本回归验证：13.553 秒找到 21 步解，扩展 30,899 个状态，自动回放结束显示魔方已复原及 21/21，浏览器无错误或警告。该界面回归不计入新的验收样本，记录见 [截图](../runs/large-model-preview.png) 与 [完成审计](../runs/large-training-checks.json)。

每组仅 5 个状态，12 步组成功更多不代表更深状态更容易；生成长度不是最短距离。独立于模型选择的验收排除精确数据与固定验证状态群，但未审计全部在线 Bellman 样本。完整报告见 [large-search-acceptance.json](../runs/large-search-acceptance.json)，浅层误差见 [test-selected-search.json](../runs/large-value/test-selected-search.json)，来源与指纹见 [大型模型卡](../models/malecns-cube-large.json)。

## 原 256 节点模型的应用验收（2026-10-12）

- 全套 **57 项自动测试通过**。
- 已导出 `models/malecns-cube.pt`，大小 **219,619 字节**，源模型是 `runs/course-value-pilot/best.pt`。图来源为真实 `MaleCNS v1.0`，含 **256 个节点、4,240 条连接**，验证 MAE 为 **0.3099936544895172**。
- 真实 CUDA 页面提交四步打乱 `L' D R2 B2`，返回 `B2 R2 D' L`；扩展 **4** 个状态，生成 **64** 个状态，耗时约 **0.26 秒**。页面自动播放返回解，并到达复原态。
- 真实页面提交八步 `R U F L D B R U`，把扩展上限设为 **1**，显示未找到解，并保留原魔方状态和 **8/8** 动作进度。
- 真实页面在八步 `R U F L D B R U`、60 秒/200,000 次扩展预算下取消搜索，显示“搜索已取消，魔方状态已保留。”；动作进度仍为 **8/8**、魔方仍未复原，控件恢复可用。随后同一服务提交 `R U F L`，成功返回 `L' F' U' R'` 并复原，确认取消后可以接收新任务。

上述页面记录是单例功能验收，不是深层成功率或运行时间保证。

完整验收记录见 [project-checks.json](../runs/project-checks.json)，真实四步成功页面见 [预览截图](../runs/project-preview.png)。最终全套 57 项自动测试再次通过，本次测试运行耗时 4.617 秒。

原始数据来自 [MaleCNS 官方下载页](https://male-cns.janelia.org/download/)，采用 CC-BY；分发项目与模型卡时保留原数据引用和署名。文献依据见 [魔方机器学习调研](RUBIK_ML_RESEARCH.md)。
