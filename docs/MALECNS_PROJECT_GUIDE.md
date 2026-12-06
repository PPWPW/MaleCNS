# MaleCNS Cube 项目学习与操作手册

这套项目用公开的雄性果蝇连接组规定一个人工循环网络的接线方式，用三阶魔方训练这个网络估计剩余步数，再让搜索程序根据估值安排候选状态的处理顺序。**训练得到的是一个状态估值函数，最终动作序列由搜索得到。** 图节点、模型参数和搜索节点是三个不同对象，理解这三者的关系就能顺着代码走完整条链。

课程提交文本与实验结论集中在 [课程报告](MALECNS_COURSE_REPORT.md)。

| 你要做什么 | 从哪一节读起 |
|---|---|
| 演示或从程序求解 | [快速调用](#一快速调用)、[本地-http-接口](#二本地-http-接口) |
| 查询真实神经元、端口、突触和活动 | [读取连接组节点](#四读取连接组节点)、[节点如何参与计算和训练](#五节点如何参与计算和训练) |
| 理解文献怎么检索、实现依据是什么 | [项目的调研路线](#三项目的调研路线) |
| 重走训练、评估、部署流程 | [从数据到部署模型](#六从数据到部署模型)、[数据隔离与如何读结果](#八数据隔离与如何读结果) |
| 理解求解器和网页分别做什么 | [搜索怎样找到路径](#七搜索怎样找到路径)、[具身界面显示了什么](#九具身界面显示了什么) |

## 一、快速调用

以下 PowerShell 命令在项目根目录运行。当前工作区已有 `.venv` 和模型，先用 `doctor` 查看脚本实际选中的解释器和设备。脚本优先读取 `MALECNS_PYTHON`，其次查找 `.venv\python.exe` 或 `.venv\Scripts\python.exe`，最后使用 `PATH` 中的 `python`。新环境需准备 Python 3.11+、NumPy 和 PyTorch，可在虚拟环境运行 `python -m pip install -e .`。重新导入 Feather 图时再安装数据依赖 `python -m pip install -e '.[data]'`。项目仓库的安装示例见 [README](../README.md) 和 [包配置](../pyproject.toml)。

```powershell
Set-Location D:\MaleCNS
.\scripts\run.ps1 doctor
Get-ChildItem models -Filter *.pt
```

### 网页、命令行和回放文件

```powershell
# 普通页面，自动打开浏览器
.\scripts\start.ps1
# 具身版页面，使用另一个端口，手动打开浏览器
.\scripts\start.ps1 -Embodied -Port 8766 -NoOpen
# 三步打乱的 CPU 求解烟雾测试
.\scripts\run.ps1 solve --scramble "R U F'" --checkpoint models/malecns-cube-xl.pt --device cpu --max-seconds 10 --max-expansions 1000
# 保存基本版离线 HTML 回放
.\scripts\run.ps1 visualize --scramble "R U F'" --checkpoint models/malecns-cube-xl.pt --device cpu --output runs/guide-replay.html --no-open
# 求解并保存具身版离线 HTML，内嵌网络活动轨迹
.\scripts\run.ps1 visualize --scramble "R U F'" --checkpoint models/malecns-cube-xl.pt --style embodied --device cpu --output runs/guide-embodied.html --no-open
# 已知动作序列时，直接生成离线回放，浏览器可单独打开成品
.\scripts\run.ps1 visualize --scramble "R U F'" --moves "F U' R'" --output runs/guide-manual-replay.html --no-open
```

普通版地址为 `http://127.0.0.1:8765/`，同一服务的具身版为 `/embodied`。上面第二条命令是另一种启动方式，可单独运行。网页上可以手动转动、随机打乱、求解、取消和回放。求解时留意 `solved`，`moves` 为动作列表，`expanded` 统计实际扩展的父状态，`generated` 统计搜索记账的生成量，含起点以及发现或改进的状态记录。`seconds` 为该次搜索计时。用 `Ctrl+C` 停止服务。若脚本执行策略限制启动，可在项目根目录运行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1`。 [启动脚本](../scripts/start.ps1) · [命令行分派](../src/malecns_cube/cli.py)

**网页和 CLI 的自动行为有差别。** 网页默认优先选择 `models/malecns-cube-xl.pt`，其次是 Large、Small，再尝试代码列出的历史检查点。XL 网页默认双向、60 秒、200,000 次扩展、权重 `15.0`、每轮最多扩展 128 个父状态。`solve` 需要显式传 `--checkpoint` 才会使用模型。`--search-strategy auto` 会依据图规模选择策略、默认权重与批量大小，CLI 的时间与扩展上限仍默认 30 秒和 20,000 次。复现论文式比较时请显式写出预算。部署用 `.pt` 已嵌入图和权重，手头有它就可以直接推理。新机器请检查实物文件，能读取 `models/*.json` 只能确认模型卡存在。 [模型解析与导出](../src/malecns_cube/project.py) · [Web 预设](../src/malecns_cube/app.py) · [XL 模型卡](../models/malecns-cube-xl.json)

### 在 Python 中把估值和搜索串起来

在 PyTorch 已安装且能 `import malecns_cube` 的项目环境中，进入根目录后运行下面的 Python。可把代码用于解释器，也可保存为自己的实验脚本。`load_checkpoint` 返回 `(model, device, saved)`，`predict` 输入 `uint8` 的 `[批大小, 54]` 数组，输出一维估值。模型对象可以多次复用。

```python
import numpy as np

from malecns_cube.bidirectional_search import solve
from malecns_cube.cube import SOLVED, apply_moves, is_solved
from malecns_cube.train import load_checkpoint, predict

model, device, saved = load_checkpoint("models/malecns-cube-xl.pt", "cpu")
start = apply_moves(SOLVED, "R U F'")
print(predict(model, np.stack([SOLVED, start]), device))

result = solve(
    start,
    heuristic=lambda batch: predict(model, batch, device),
    heuristic_name=saved["graph"]["metadata"]["source"],
    max_seconds=10,
    max_expansions=1000,
    heuristic_weight=15.0,
    expansion_batch_size=128,
)
print(result.to_dict())
if result.solved:
    assert is_solved(apply_moves(start, result.moves))
```

Python 求解器可接受调用者提供的合法 54 色块状态。面顺序为 `U R F D L B`，每面按 3×3 行顺序展平，并使用相同顺序对应的颜色编号 `0..5`。优先用 `apply_moves(SOLVED, ...)` 生成示例。对外部状态可先用 `state_to_perm` 检查实物魔方的中心、块身份、角块扭转、棱块翻转及置换奇偶性是否可实现。普通模型输出的估值即使在复原态也可以略大于零，搜索以精确复原判定为准。 [魔方表示](../src/malecns_cube/cube.py) · [检查点与预测](../src/malecns_cube/train.py) · [状态合法性](../src/malecns_cube/bidirectional_search.py)

## 二、本地 HTTP 接口

先启动服务，再在第二个 PowerShell 窗口调用。任务执行期间可以轮询进度。`completed` 表示搜索已返回，请以 `result.solved` 判断有无合法解，`result.reason` 说明停止原因。

```powershell
$base = 'http://127.0.0.1:8765'
(Invoke-RestMethod "$base/api/status").model
$payload = @{ scramble = "R U F'"; max_seconds = 10; max_expansions = 1000 } | ConvertTo-Json
$job = Invoke-RestMethod "$base/api/solve" -Method Post -ContentType application/json -Body $payload
do {
    Start-Sleep -Milliseconds 300
    $state = Invoke-RestMethod "$base/api/jobs/$($job.job_id)"
    $state.progress
} while ($state.status -in @('queued', 'running'))
$state.result
```

| 方法和路由 | 输入与用途 |
|---|---|
| `GET /api/status` | 当前模型、默认预算和最近一次任务 |
| `POST /api/solve` | `scramble` 为动作字符串或数组，预算字段可选，返回 `job_id` 和 HTTP 202 |
| `GET /api/jobs/{id}` | 返回任务状态，过程中可有 `live_spikes`，结束后包含求解结果或错误 |
| `POST /api/jobs/{id}/cancel` | 请求取消，空请求体即可。单批正在执行的推理会先返回 |
| `GET /api/anatomy` | 返回界面的底图和模型节点坐标、角色、符号及部分结构边，二进制数组按 Base64 传输 |
| `POST /api/trace` | JSON 传 `scramble` 和 `moves`，采样初始状态和后续回放状态的模型活动。后端最多执行前 96 个回放动作来生成轨迹 |

服务只绑定 `127.0.0.1`，同时执行一个搜索任务，第二个并发提交会返回 409。该 HTTP 接口用动作历史重建状态，搜索器接到的是重建后的数组。需要完整 body ID 查询、全量边或任意一层的原始张量时，使用以下 Python 入口。 [HTTP 服务实现](../src/malecns_cube/app.py) · [轨迹和结构数据](../src/malecns_cube/anatomy.py)

## 三、项目的调研路线

仓库可核对的调研记录是 `docs/RUBIK_ML_RESEARCH.md`，记录的检索与核对日期为 2026 年 10 月 12 日，整理了 15 项核心研究、作者代码入口和后续备选实验。配套 BibTeX 可以核对标题、作者、版本。历史调研没有留下逐条检索日志，下面的检索词是可自行复做的路线。技术选择以最终源码和运行产物为准，例如研究笔记当时描述的是早期单向搜索。 [文献检索记录](RUBIK_ML_RESEARCH.md) · [BibTeX](rubik_ml_references.bib)

1. **先固定实验单位。** 关键词 `Rubik's Cube half-turn metric HTM diameter`，核对三阶、18 个动作、半转算一步以及最短距离的定义。保存每篇文章使用的动作度量和测试状态生成方法，后续才有共同分母。 [三阶魔方群直径的原论文](https://doi.org/10.1137/120867366)
2. **查怎样从状态得到学习信号。** 关键词 `DeepCubeA approximate value iteration cost to go weighted A*`。看原论文目标如何向邻居查询、怎样从复原态生成训练样本、估值怎样进入搜索。对应本项目的 `bellman_targets` 和 `g + wV`，本项目另外加入浅层精确锚点并采用连接组循环网络。 [DeepCubeA 原论文](https://deepcube.igb.uci.edu/static/files/SolvingTheRubiksCubeWithDeepReinforcementLearningAndSearch_Final.pdf) · [本项目的备份目标](../src/malecns_cube/value_iteration.py)
3. **同时查替代路线。** 用 `EfficientCube self-supervised reverse action beam search` 和 `CayleyPy Rubik distance random walk beam search` 对照逆向动作学习与距离代理。阅读时分开记网络输出、标签来源和搜索预算。最终代码的 XL 主线采用标量价值学习与双向加权搜索。 [EfficientCube 原论文](https://arxiv.org/abs/2106.03157) · [CayleyPy 正式论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)
4. **查连接组原始数据与字段。** 用 `MaleCNS v1.0 Janelia flat connectome body annotations neurotransmitters weights`，在发布方核对版本、许可、数据表和下载地址。本地清单记录了三份文件的字节数和 SHA-256。 [Janelia 官方下载页](https://male-cns.janelia.org/download/) · [数据文件清单](../data/raw/download-manifest.json)

每读一篇论文，可以用一行记下「问题定义、训练标签、模型输出、搜索器、测试分布、预算、硬件、指标」。本项目浅层 BFS 的距离误差、深打乱搜索的复原率和不同论文的最短路比例回答不同问题，只有口径明确后才适合比较。

## 四、读取连接组节点

### 从原始表到可训练子图

MaleCNS v1.0 的注释表提供神经元身份和类别，递质表给出约定的共识预测字段，连接表每行记录一个突触前 body、突触后 body 以及该方向的接触数量。原始表适合查神经元注释，模型只需要其中筛出的节点、边、计数和符号。工程中合计约 1.11 GB 的三份原表已有本地校验清单。 [官方数据说明](https://male-cns.janelia.org/download/) · [原表与指纹](../data/raw/download-manifest.json)

导入器先选出 `status=Traced`、`superclass=cb_intrinsic` 且共识递质属于支持集合的 body ID，再按 ID 升序取前 `max_nodes` 个。之后保留两端都在集合内且达到 `min_synapses` 的有向连接，同向重复对汇总，最后删除孤立节点并重映射紧凑索引。项目采用的全局符号约定是 ACh 为正，GABA、谷氨酸和组胺为负，其他递质与未知项排除。选图依据是可复现的数据规则，正负号是受体无关的建模近似。真实身体编号、方向和接触数来自发布数据，端口用途和动力学由项目定义。 [导入逻辑与符号表](../src/malecns_cube/graph.py)

### 查询配对、端口及单个节点

| 字段 | 应如何解释 |
|---|---|
| `node_ids[i]` | 紧凑索引 `i` 对应的官方 body ID。跨不同模型匹配节点时用 body ID |
| `sources[e]`、`targets[e]` | 第 `e` 条边的源和目标索引。若构造权重矩阵，行是目标、列是源 |
| `counts[e]` | 该有向神经元对的接触数。边数是配对数，接触数可以逐边求和 |
| `signs[i]` | 源节点 `i` 赋予其出边的符号。递质原名需按 body ID 回查原始表 |
| `model.input_nodes`、`model.output_nodes` | 已加载检查点本身的输入和输出端口，顺序对应适配层的列位 |
| `connection_weights()[e]` | 第 `e` 条边训练后的有效传播系数，与 `counts[e]` 使用同一边序 |

下例可独立运行。从 `.npz` 可以只读基本拓扑。从 `.pt` 可以在没有原始文件时同时取拓扑、端口与已训练系数。通过断言可以检查两个来源的图是否相同，若只拿到 `.pt` 可跳过 `.npz` 的两行。

```python
import numpy as np

from malecns_cube.graph import ConnectomeGraph
from malecns_cube.train import graph_from_checkpoint, load_checkpoint

model, _, saved = load_checkpoint("models/malecns-cube-xl.pt", "cpu")
graph = graph_from_checkpoint(saved["graph"])
local = ConnectomeGraph.load("data/processed/malecns-4096.npz")
assert local.fingerprint() == graph.fingerprint()
print(graph.summary())

inp = model.input_nodes.cpu().numpy()
out = model.output_nodes.cpu().numpy()
print("输入端口示例", graph.node_ids[inp[:5]])
print("输出端口示例", graph.node_ids[out[:5]])

body_id = int(graph.node_ids[inp[0]])  # 可换成想查的官方 body ID
id_to_index = {int(body): pos for pos, body in enumerate(graph.node_ids)}
i = id_to_index[body_id]
role = "输入" if i in inp else "输出" if i in out else "普通循环节点"
incoming = np.flatnonzero(graph.targets == i)
outgoing = np.flatnonzero(graph.sources == i)
weights = model.connection_weights().detach().cpu().numpy()
base = model.base_weights.cpu().numpy()
print("节点", body_id, "内部索引", i, role, "源符号", int(graph.signs[i]))
print("入边/出边数", len(incoming), len(outgoing))
print("入/出接触总数", graph.counts[incoming].sum(), graph.counts[outgoing].sum())
strongest = outgoing[np.argsort(-np.abs(weights[outgoing]))[:5]]
for e in strongest:
    print("有向边", int(graph.node_ids[graph.sources[e]]), "->",
          int(graph.node_ids[graph.targets[e]]), "接触数", graph.counts[e],
          "基准系数", base[e], "有效系数", weights[e])
```

用当前 XL 权重运行示例，首个输入端口是 body ID `10473`，它在子图的紧凑索引为 `165`，有 243 条入边、292 条出边。它指向 `10567` 的有向边原始接触数为 `270`，计算出的基准系数约为 `−0.1439`，训练后有效系数约为 `−0.1711`。以小数精度读有效边权，整数索引用于回查图中的行和节点。

常见场景下，初始模型选接触总量最高的出边节点作输入端口，再从剩余节点中按入接触总量选输出端口。XL 扩容沿用旧 body ID 和端口顺序，只追加新端口，所以 `select_ports(graph, 512)` 得到的重新排序不能直接当作部署模型的端口。要检查实际部署的有向路径，可把上例中的 `graph`、`inp`、`out` 直接传给 `inspect_graph(graph, model.internal_steps, len(inp), inp, out)`。CLI 的 `inspect-graph --graph ... --ports 512 --internal-steps 12` 使用按图重选的端口，适合审计该选择规则。对实际端口而言，有 `k` 条边的传递路径至少需要 `k+1` 次更新，因为第 1 次才注入输入。结构上可达也可能受符号抵消、ReLU 或截断影响。 [端口选择](../src/malecns_cube/graph.py) · [扩容端口继承](../src/malecns_cube/expand_model.py) · [结构可达性](../src/malecns_cube/diagnostics.py)

要查某个 body ID 的递质原名，可在上述代码后加载本地原始递质表。部署文件只保留建模所需的符号。用原始注释表的 `bodyId` 可进一步查 `type` 等标注，具体字段以 `table.column_names` 为准。 [原表导入字段](../src/malecns_cube/graph.py)

```python
import pyarrow.compute as pc
import pyarrow.feather as feather

table = feather.read_table(
    "data/raw/body-neurotransmitters-male-cns-v1.0.feather",
    columns=["body", "consensus_nt"],
)
print(table.filter(pc.equal(table["body"], body_id)).to_pylist())
```

## 五、节点如何参与计算和训练

### 一个状态如何通过网络

XL 中每个样本的 54 个颜色分别做 6 维独热编码，得到 324 维输入。编码器 `324 → 2048 → 512` 后接 `softplus`，把 512 个值放进输入端口，其余节点的外部驱动为零。输出端口也只有 512 个，在 12 次循环更新后，经 `512 → 2048 → 1` 的读出层和 `softplus` 得到非负的距离估值。每个样本的循环活动从全零开始，所编码的输入驱动在每一轮都加入，网络对下一批魔方重新开始计算。 [前向传播与参数](../src/malecns_cube/models.py)

设第 `e` 条有向边从源节点 `j` 指向目标 `i`，计数为 `c[e]`。目标所有入边的接触数之和记为 `C[i]`，源的符号记为 `s[j]`，该边的可学习参数为 `z[e]`。部署网络中的计算可写成：

```text
基准边权 base[e] = 0.5 × s[j] × c[e] / max(C[i], 1)
缩放系数 scale[e] = (softplus(z[e]) + 10⁻⁶) / (ln(2) + 10⁻⁶)
有效权重 W[i,j] = base[e] × scale[e]

活动 h(0) = 0
本轮更新量 u(t) = min(5, ReLU(W · h(t-1) + drive + bias))
新活动 h(t) = (1 − alpha) ⊙ h(t-1) + alpha ⊙ u(t)
每个节点的 alpha = sigmoid(alpha_logit)
```

`⊙` 表示逐节点相乘。正的缩放系数保证有效权重始终跟随源递质符号，`z=0` 时缩放为 1。同一条边的参数在全部 12 次更新中共享，模型把图实现为稀疏或稠密矩阵。XL 选择稠密计算，矩阵只有图中真实连接的位置可以填入参数生成的值。单个负号源的非负活动会对目标更新量作负贡献，是否最终抑制输出还取决于其他入边、偏置、历史活动和非线性。 [矩阵及缩放实现](../src/malecns_cube/models.py)

### 误差从读出层怎么传回节点

每个训练样本只有一个距离目标。在线网络算出估值，损失按均方误差计算。PyTorch 对 12 轮展开的计算反向传播，读出端口、输入编码器、节点更新参数及边增益沿实际依赖收到梯度。某个普通循环节点可以通过后续更新影响输出端口，即使它没有独立标签。`edge_logscale`、`bias`、`alpha_logit` 和适配层参数由 Adam 更新。body ID、边连接方向、原始接触数及基准符号保存在图或模型缓冲区。由于路径有限、样本差异和激活截断，某条边接入反向图也可能在这一批中没有有效梯度。冻结图对照把边幅度、节点偏置和更新系数一起冻结，仍训练两端适配层。 [监督训练循环](../src/malecns_cube/train.py) · [Bellman 训练循环](../src/malecns_cube/value_iteration.py) · [冻结对照实现](../src/malecns_cube/models.py)

### 从代码观察实际活动和梯度

在第四节的查询代码后运行下面的例子。`trace_states` 返回普通前向估值和 13 张 `[批大小, 4096]` 张量。`waves[0]` 是用于显示的截断输入驱动，`waves[1]` 到 `waves[12]` 是实际迭代结果。`trace_states` 在无梯度模式下运行。若要看梯度，直接调用 `model(...)` 并执行 `backward()`，示例只计算梯度，磁盘检查点不会变化。 [轨迹实现](../src/malecns_cube/models.py)

```python
import torch

from malecns_cube.cube import SOLVED, apply_moves

x = torch.as_tensor(np.stack([SOLVED, apply_moves(SOLVED, "R U F'")]),
                    dtype=torch.uint8)
values, waves = model.trace_states(x)
print("估值", values.tolist())
print("传播张量", len(waves), tuple(waves[-1].shape))
print("该 body ID 的显示驱动与 12 轮活动", [float(w[1, i]) for w in waves])

model.train()
model.zero_grad(set_to_none=True)
target = torch.tensor([0.0, 3.0])  # 示例中可独立核实的浅层距离
loss = torch.nn.functional.mse_loss(model(x), target)
loss.backward()
print("节点偏置梯度", float(model.bias.grad[i]))
print("节点更新参数梯度", float(model.alpha_logit.grad[i]))
print("该节点出边增益梯度", model.edge_logscale.grad[strongest].tolist())
print("本批非零边梯度数", int(torch.count_nonzero(model.edge_logscale.grad)))
```

轨迹用于观察活动的传播和变化。如果要回答「去掉某个节点或一条边，求解会怎样」，需要保持状态、模型、预算一致做受控干预，并看多组样本的估值或求解差异。单次高活动或高梯度只能说明这次前向或反向中测到的量。

## 六、从数据到部署模型

### 监督数据怎样产生

魔方状态存为 54 个颜色索引，动作是预先按几何算好的 54 位索引置换。从复原态出发做完整的浅层广度优先搜索（BFS），每个动作的代价均为 1，第一次访问某个颜色状态时记录精确距离。由于动作可逆，从复原态到该状态的距离就是回到复原态的距离。队列按深度逐层扩张，以 54 个色块的字节串去重。举例说，`R R` 的结果等价于 `R2`，BFS 记录 1。若生成的状态数将超过 `--max-states`，构建会报错并停止，以免保存截断数据。 [动作和相继状态](../src/malecns_cube/cube.py) · [BFS 与划分](../src/malecns_cube/dataset.py)

| 精确数据文件 | 最大深度 | 总数 | 训练 / 验证 / 测试 |
|---|---:|---:|---:|
| `shallow-depth4.npz` | 4 | 46,741 | 37,393 / 4,674 / 4,674 |
| `shallow-depth5.npz` | 5 | 621,649 | 497,319 / 62,165 / 62,165 |

复原态固定放在训练集，其余状态以种子 42 打散后约按 8:1:1 划分。浅层监督用精确距离训练，按距离层逆频率有放回抽样，可让较稀少的近复原状态在训练中获得足够权重。常规验证和测试对各自划分的全部状态等权计入总体 MAE。深度 5 测试的 62,165 个状态中有 57,460 个真实距离为 5，因此总体 MAE 主要受这一层影响。 [监督实现](../src/malecns_cube/train.py) · [宽端口测试结果](../runs/xl-wide-value/test-selected.json)

### Bellman 学习怎样延伸到浅层以外

从复原态随机执行一串合法动作，产生待学习的父状态，生成时避免连续转同一个面。随机序列的长度只控制采样范围。每个父状态仍完整枚举 18 个后继，由未参与当步反传的目标网络给出估值，取最小的一个加 1 作为回归目标。若父状态已经复原，目标为 0。若某个后继已经复原，它用于求最小值的距离也强制为 0。比如目标网络对三个候选后继打出 `4.2`、`5.1`、`3.8`，其余候选都更高，那么目标是 `4.8`。精确真值只来自 BFS 样本，随机状态的目标来自当前目标网络的近似。 [单步 Bellman 目标](../src/malecns_cube/value_iteration.py)

XL 宽端口配置使用 512 个样本一批，其中 384 个走 Bellman 目标，128 个使用精确锚点。每批强制第一个锚点为复原态，其他锚点由训练集按距离层抽取。目标网络每 200 步同步一次。采样长度上限从 8 开始，每 200 步增加 1，最高 30，实际长度在当前范围内随机取值。训练使用 Adam、梯度裁剪、CUDA 上的 FP16 自动混合精度，学习率按余弦计划从 `8×10⁻⁵` 降到 `1×10⁻⁵`。MSE 是被优化的损失，MAE 用于浅层误差报告及其中一条检查点选择规则。 [宽端口 TOML](../configs/connectome-xl-wide-value.toml) · [训练清单](../runs/xl-wide-value/manifest.json)

### 用真正的检查点走一轮目标计算和优化

下面从 256 节点监督检查点加载在线网络，再在内存里复制一份冻结的目标网络。两行魔方分别由 `R` 与 `R U` 生成。对 `R`，执行 `R'` 的后继恰好是复原态，可以亲眼看到程序把该后继的预测替换为 0。对 `R U`，先将 18 个后继按估值排序，再和实际的 `bellman_targets` 输出比对。末尾执行一次 Adam，追踪一条实际收到梯度的出边，比较其学习参数、有效权重和源/目标 body ID。这一轮用两条 Bellman 样本和一条复原态锚点演示数据流，正式训练的批量和采样配置见上文。

```python
from copy import deepcopy

import numpy as np
import torch

from malecns_cube.cube import MOVES, SOLVED, apply_moves, successors
from malecns_cube.train import graph_from_checkpoint, load_checkpoint, predict
from malecns_cube.value_iteration import bellman_targets

checkpoint = "runs/course-supervised/best.pt"
online, device, saved = load_checkpoint(checkpoint, "cpu")
target_net = deepcopy(online).eval().requires_grad_(False)
graph = graph_from_checkpoint(saved["graph"])
parents = np.stack([apply_moves(SOLVED, "R"), apply_moves(SOLVED, "R U")])
targets = bellman_targets(target_net, parents, device)

for label, parent, bellman in zip(("R", "R U"), parents, targets.tolist()):
    children = successors(parent)
    values = predict(target_net, children, device)
    goal = (children == SOLVED).all(axis=1)
    corrected = np.where(goal, 0.0, values)
    order = np.argsort(corrected)[:3]
    print(label, [(MOVES[k], round(float(values[k]), 4),
                   round(float(corrected[k]), 4)) for k in order], "目标", bellman)
    np.testing.assert_allclose(bellman, 1 + corrected.min(), rtol=1e-6)
assert targets[0].item() == 1.0

x = torch.as_tensor(np.vstack([parents, SOLVED]), device=device)
y = torch.cat([targets, torch.zeros(1, device=device)])
optimizer = torch.optim.Adam(online.parameters(), lr=1e-4)
online.train()
optimizer.zero_grad(set_to_none=True)
loss = torch.nn.functional.mse_loss(online(x), y)
loss.backward()
edge = int(online.edge_logscale.grad.abs().argmax())
source = int(graph.node_ids[graph.sources[edge]])
destination = int(graph.node_ids[graph.targets[edge]])
gradient = float(online.edge_logscale.grad[edge])
with torch.no_grad():
    old_scale = float(online.edge_logscale[edge])
    old_weight = float(online.connection_weights()[edge])
    target_scale = float(target_net.edge_logscale[edge])
optimizer.step()
with torch.no_grad():
    new_scale = float(online.edge_logscale[edge])
    new_weight = float(online.connection_weights()[edge])
print("loss", loss.item(), "edge", (source, destination), "gradient", gradient)
print("logscale", old_scale, "->", new_scale, "weight", old_weight, "->", new_weight)
assert gradient != 0 and old_scale != new_scale
assert np.sign(old_weight) == np.sign(new_weight)
assert target_net.edge_logscale.grad is None
assert float(target_net.edge_logscale[edge]) == target_scale
```

结果中每个候选动作后面的两个数依次是原始估值和经过终点处理的估值。用仓库的监督检查点在 CPU 上运行时，`R` 行的 `R'` 从约 `0.1405` 被置为 `0`，因此目标等于 `1`。`R U` 行的最小估值约为 `1.0289`，对应 `U'`，所以目标约为 `2.0289`。此处 `U'` 的真实后继是只转了 `R` 的状态，精确距离为 `1`。二者相差约 `0.0289`，就是这个例子里 Bellman 目标继承的估值误差。一次 Adam 更新让本批梯度绝对值最大的 `10115 → 10172` 边从 `−0.1410710` 变为约 `−0.1410790`，符号仍然为负。出边参数的变化发生在本次加载的在线模型里，脚本没有保存操作。正式训练将这种更新重复很多次，并周期性地把在线参数复制给目标网络。 [目标与在线更新](../src/malecns_cube/value_iteration.py) · [实际权重与固定符号](../src/malecns_cube/models.py)

### 项目实际走过的路线

| 段落 | 检查点从哪来、做了什么 | 历史用时与峰值显存 |
|---|---|---|
| 256 节点试点 | 4,240 边、16 输入与 16 输出端口。深度 4 数据上 40 轮监督，试做 2,000 步 Bellman，另运行 4 组×3 种子对照。 [监督](../runs/course-supervised/summary.json) · [价值迭代](../runs/course-value-pilot/summary.json) · [对照记录](../runs/real-benchmark/REPORT.md) | 87.6 秒 + 135.0 秒，约 25 MiB |
| 2,048 节点 Large | 141,849 边、每侧 128 端口。深度 5 数据上 30 轮监督，再用监督权重开始 12,000 步 Bellman，部署 Large 来自 `best-search.pt`。 [监督](../runs/large-supervised/summary.json) · [价值迭代](../runs/large-value/summary.json) · [模型卡](../models/malecns-cube-large.json) | 15.1 + 21.9 分钟，约 216 / 149 MiB |
| 4,096 节点 XL 第一轮 | 396,317 边、每侧 128 端口，从 Large 部署模型扩图至 4,096 节点，适配器隐藏宽度 1,024，训练 60,000 步。 [初始化卡](../runs/xl-initialization/model.json) · [训练](../runs/xl-value/summary.json) | 约 4 小时 50 分钟，383 MiB |
| 4,096 节点 XL 宽端口 | 从第一轮 `last.pt` 将原图每侧端口拓宽至 512，适配器隐藏宽度 2,048，共 3,171,870 个参数，再训练 12,000 步。最终部署选第 9,000 步。 [初始化卡](../runs/xl-wide-initialization/model.json) · [训练](../runs/xl-wide-value/summary.json) · [模型卡](../models/malecns-cube-xl.json) | 约 66.4 分钟，1,071 MiB |

峰值显存是日志记录的 PyTorch 分配值。用时和吞吐与设备、评估和保存开销都有关，适合用作本机估算，而非跨机器保证。依据历史顺序，试点和对照提供设计证据，主线的 Large 监督是在新图上新训的分支。

扩图时按 body ID 对齐旧节点与原有端口，把旧边的有效权重迁移到新图。新增入边会改变归一化分母，初始化器通过重新解边增益抵消旧边受分母变化的影响，给新边较小的初始幅度。拓宽端口时保留原有权重和端口顺序，新增输入的驱动初始设得很小，随后训练适配器与连接组参数。旧边数值近似保持的审计与整体模型预测一致是不同条件，扩图允许新路径影响结果。扩容输出标记为待训练，在正式应用、模型导出前要经过训练和验证。 [扩容实现](../src/malecns_cube/expand_model.py) · [部署验证](../src/malecns_cube/project.py)

### 实际运行训练与复现

如果只想确认训练链条可用，在已有子图和浅层数据的前提下，从小模型跑一轮，使用单独的输出路径：

```powershell
.\scripts\run.ps1 train --config configs/connectome-supervised.toml --epochs 1 --device auto --output runs/guide-smoke-supervised
```

### 在独立目录中复现完整训练链

以下各段在同一个 PowerShell 窗口、项目根目录按顺序运行。默认用已有的两个子图和深度 5 数据，新训练目录以当前时间命名。如果要从公开原表复建数据，可在后续训练之前插入第二段可选命令。历史 CUDA 运行中，窄端口阶段约 4 小时 50 分钟，随后宽端口约 66 分钟，两者之前还有约 37 分钟的 Large 训练。快速跟一轮训练的数据流时，直接选上文的一轮小模型命令或 Bellman 演示即可。 [训练入口配置](TRAINING.md) · [完整历史阶段](#项目实际走过的路线)

```powershell
$guideRun = "runs/guide-repro-$(Get-Date -Format yyyyMMdd-HHmmss)"
if (Test-Path -LiteralPath $guideRun) { throw "Choose a new output directory: $guideRun" }
New-Item -ItemType Directory -Path "$guideRun/configs" | Out-Null
$guideDataset = 'data/processed/shallow-depth5.npz'
$guideLargeGraph = 'data/processed/malecns-2048.npz'
$guideXLGraph = 'data/processed/malecns-4096.npz'

function Invoke-MaleCns {
    & .\scripts\run.ps1 @args
    if ($LASTEXITCODE -ne 0) { throw "MaleCNS command failed: $($args[0])" }
}

function New-GuideConfig {
    param([string]$Template, [string]$Name, [hashtable]$Fields)
    $target = "$guideRun/configs/$Name.toml"
    $config = Get-Content -LiteralPath "configs/$Template.toml" -Raw -Encoding UTF8
    foreach ($key in $Fields.Keys) {
        $pattern = '(?m)^' + [regex]::Escape($key) + '[ \t]*=[ \t]*"[^"\r\n]*"[ \t]*\r?$'
        if ([regex]::Matches($config, $pattern).Count -ne 1) {
            throw "Expected exactly one string field named $key in $Template"
        }
        $config = [regex]::Replace($config, $pattern, "$key = `"$($Fields[$key])`"")
    }
    [System.IO.File]::WriteAllText((Join-Path (Get-Location).Path $target), $config)
    $target
}
```

可选的复建步骤使用现有 `data/raw`，原表缺失时下载到新目录。`download-data` 会计算原表哈希并写入该下载目录的清单。`--metadata-only` 只下载两份元数据，构图仍需要连接表。现有的深度 5 数据可由相同种子和源码重建，历史阶段对比时还需核对数据内容与划分指纹。 [下载命令](../src/malecns_cube/download.py) · [图导入](../src/malecns_cube/graph.py) · [数据划分及指纹](../src/malecns_cube/dataset.py)

```powershell
$guideRaw = 'data/raw'
$guideAnnotations = 'body-annotations-male-cns-v1.0-minconf-0.5.feather'
$guideTransmitters = 'body-neurotransmitters-male-cns-v1.0.feather'
$guideWeights = 'connectome-weights-male-cns-v1.0-minconf-0.5.feather'
$guideRequired = @($guideAnnotations, $guideTransmitters, $guideWeights)
if ($guideRequired | Where-Object { -not (Test-Path -LiteralPath "$guideRaw/$_") }) {
    $guideRaw = "$guideRun/raw"
    Invoke-MaleCns download-data --output $guideRaw
}
$guideDataset = "$guideRun/data/shallow-depth5.npz"
$guideLargeGraph = "$guideRun/data/malecns-2048.npz"
$guideXLGraph = "$guideRun/data/malecns-4096.npz"
Invoke-MaleCns import-graph --max-nodes 2048 --annotations "$guideRaw/$guideAnnotations" `
    --neurotransmitters "$guideRaw/$guideTransmitters" --weights "$guideRaw/$guideWeights" --output $guideLargeGraph
Invoke-MaleCns import-graph --max-nodes 4096 --annotations "$guideRaw/$guideAnnotations" `
    --neurotransmitters "$guideRaw/$guideTransmitters" --weights "$guideRaw/$guideWeights" --output $guideXLGraph
Invoke-MaleCns build-dataset --depth 5 --max-states 700000 --seed 42 --output $guideDataset
```

四份配置的训练轮数、随机种子和验证策略沿用现有 TOML。路径重写只发生在本次运行目录里的副本。每一阶段从上一阶段的明确产物开始，改一个 `--output` 只会改当前训练输出，后序配置的 `init_checkpoint` 也要跟着更新。下面以已有 CUDA 环境为例。 [全部训练配置](../configs/) · [检查点生成](../src/malecns_cube/value_iteration.py)

```powershell
$guideSup = New-GuideConfig 'connectome-large-supervised' 'large-supervised' @{
    dataset = $guideDataset
    graph = $guideLargeGraph
    output = "$guideRun/large-supervised"
}
Invoke-MaleCns train --config $guideSup --device cuda

$guideLarge = New-GuideConfig 'connectome-large-value' 'large-value' @{
    dataset = $guideDataset
    init_checkpoint = "$guideRun/large-supervised/best.pt"
    output = "$guideRun/large-value"
}
Invoke-MaleCns train-value --config $guideLarge --device cuda
Invoke-MaleCns export-model --checkpoint "$guideRun/large-value/best-search.pt" `
    --output "$guideRun/models/large.pt"

Invoke-MaleCns expand-model --checkpoint "$guideRun/models/large.pt" --graph $guideXLGraph `
    --encoder-hidden 1024 --readout-hidden 1024 --new-edge-logscale -2 --output "$guideRun/xl-init/model.pt"
$guideXL = New-GuideConfig 'connectome-xl-value' 'xl-value' @{
    dataset = $guideDataset
    init_checkpoint = "$guideRun/xl-init/model.pt"
    output = "$guideRun/xl-value"
}
Invoke-MaleCns train-value --config $guideXL --device cuda

Invoke-MaleCns expand-model --checkpoint "$guideRun/xl-value/last.pt" --graph $guideXLGraph `
    --ports 512 --encoder-hidden 2048 --readout-hidden 2048 --output "$guideRun/xl-wide-init/model.pt"
$guideWide = New-GuideConfig 'connectome-xl-wide-value' 'xl-wide-value' @{
    dataset = $guideDataset
    init_checkpoint = "$guideRun/xl-wide-init/model.pt"
    output = "$guideRun/xl-wide-value"
}
Invoke-MaleCns train-value --config $guideWide --device cuda
```

跑完后先看各阶段 `summary.json` 与验证曲线。新跑出来的 `best.pt` 代表**本次**浅层误差最优，`last.pt` 与 `best-search.pt` 也是可比较的候选。保持开发状态和搜索预算一致，在开发集上选择检查点与权重，再把选中且已经训练的检查点导出到 `$guideRun/models/`。同样的配置也可能因设备、耗时限制或候选排序出现不同的最佳步数。仓库中的 80/80 是既有模型的验收记录。复现它的证据应以第八节的发布权重、样本和预算为准。

| 顺序 | 命令与关键输入 |
|---|---|
| 1 | `train` 使用 `connectome-large-supervised.toml`，输入 2,048 节点图与深度 5 数据，产出 `best.pt` |
| 2 | `train-value` 使用 `connectome-large-value.toml`，将上一步的 `best.pt` 作为 `init_checkpoint`，用 `best-search.pt` 导出 Large |
| 3 | `expand-model` 将 Large 导出的 `.pt` 加 4,096 节点图，传 `--encoder-hidden 1024 --readout-hidden 1024 --new-edge-logscale -2`，写出 XL 初始化 |
| 4 | `train-value` 使用 `connectome-xl-value.toml` 读 XL 初始化，取本轮 `last.pt` |
| 5 | `expand-model` 读上一步的 `last.pt` 与同一 4,096 节点图，传 `--ports 512 --encoder-hidden 2048 --readout-hidden 2048` |
| 6 | `train-value` 使用 `connectome-xl-wide-value.toml` 读宽端口初始化，按验证表现挑候选，再用开发集选择部署组合 |

对已有历史产物，下面两条命令能完成重新导出及一次全浅层测试，写入新位置。默认脚本启动顺序仍指向现有 `models/`，想试新导出的模型可给 `start.ps1` 传 `-Checkpoint runs/guide-export/model.pt`。 [便携导出](../src/malecns_cube/project.py) · [评估入口](../src/malecns_cube/train.py)

```powershell
.\scripts\run.ps1 export-model --checkpoint runs/xl-wide-value/best.pt --output runs/guide-export/model.pt
.\scripts\run.ps1 evaluate --checkpoint models/malecns-cube-xl.pt --dataset data/processed/shallow-depth5.npz --device auto --split test --output runs/guide-eval/xl-test.json
```

`manifest.json` 记下版本、种子、设备、数据与划分指纹、采样和验证协议。`metrics.jsonl` 逐条记录训练、锚点损失、浅层验证及搜索验证，`summary.json` 给出训练汇总。`best.pt` 追踪最低浅层验证 MAE，可能保留第 0 步热启动。`best-search.pt` 追踪训练中固定搜索验证的表现，在一开始可能短暂记录第 0 步，未训练扩容起点会被后续首次训练评估替换。`last.pt` 保存最近一次记录的在线网络、目标网络、Adam 状态和随机数状态。`train-value --resume` 需要原输出目录、同协议和完整 `last.pt`，`--steps` 表示新总步数。当前实现未序列化 AMP 的 GradScaler 或余弦调度器状态，需要逐步复核时应比较训练日志，尤其是宽端口的恢复运行。 [快照与恢复实现](../src/malecns_cube/value_iteration.py)

### 要改某个实验变量，应从哪里动手

| 目标 | 改动位置 | 对照时固定的量 |
|---|---|---|
| 比较真实图与保度重连图 | 给 `benchmark --graph` 传原始真实子图。命令自行构造冻结图、保度重连图和接近参数量的 MLP。用新的 `--output` 保存 | 按同一批种子、划分和预算逐组比较。真实、冻结和重连模型共享端口 |
| 换可训练子图规模 | 用 `import-graph --max-nodes` 生成新 `.npz`，在监督 TOML 的 `[model].graph` 中指定。只有能核验旧节点和旧边全部包含时才用 `expand-model` 迁移 | 同一份精确数据、同一任务口径。记下节点、边、端口、内部步数和适配器参数量 |
| 看锚点比例的影响 | 在两个副本里改 `[training].anchor_fraction`，各自从同一 `init_checkpoint` 新开训练 | 固定图、训练步数、种子、随机长度范围和测试数据。分别比较浅层与搜索表现 |
| 调整启发式权重或预算 | 只对 `solve` 或 `evaluate-search` 传相应参数。训练期候选比较的设置在 TOML 的 `[search_validation]` | 固定推理权重、状态列表、设备和搜索策略。做选参时使用开发状态，选定后再用最终验收 |
| 换精确划分种子 | 用 `build-dataset --seed` 生成新文件并重新训练或记录新协议 | 用同一模型跨划分直接评估会触发指纹校验，比较时先明确数据口径 |

浅层验证变好但求解不变时，先查看开发状态是否太浅、成功率是否饱和，以及预算是否一致。Bellman MSE 偏小只能说明在线网络较好拟合了当时的目标网络。它没有直接给出深层真实距离误差。 `best.pt` 和 `best-search.pt` 分开保存正是为了保留这两类证据。 [基准入口](../src/malecns_cube/benchmark.py) · [训练验证选取规则](../src/malecns_cube/search_validation.py)

## 七、搜索怎样找到路径

### 单向加权 A*

当前状态进入优先队列。搜索为每个候选记录已经花费的步数 `g` 和父状态，向模型询问剩余步数估值 `h`，以 `g + w × max(0, h)` 排序。模型在这一步处理一批状态，输出同样数量的标量。搜索器负责列举动作、去重、处理较低的到达代价、保存父指针和识别复原态。零启发式将 `h` 视为 0，优先级退化为只考虑已花费步数。批量扩展一次从同一前沿处理多个父状态，再合并候选调用模型，这提高批量推理的利用率，也会改变节点处理顺序。 [单向实现](../src/malecns_cube/search.py)

### XL 的双向搜索

1. 从当前状态和复原态各建立一个前沿，交替处理各自的一批父状态。两侧共享时间和扩展上限，各自保留最好代价和父指针。
2. 当前网络学习的是「某状态到复原态」，而反向搜索需要「某状态到本次打乱起点」。办法是给贴纸分配 54 个唯一编号，使用精确置换表示。在代码的乘法约定下，令目标置换为 `t`、候选为 `p`，送给估值网络的是 `t⁻¹p` 对应的颜色状态。左乘 `t⁻¹` 保持每一步的动作邻接，因此这个新状态到复原态的真实距离等于候选到目标的距离，模型输出仍是该距离的近似。
3. 双向扩展时跳过与上一步同面的三个动作。任意两个相邻同面动作可合成一次同面转动或抵消，例如 `R R` 等价于 `R2`。在该实现中首轮最多试 18 个动作，之后每个父状态最多试 15 个。Bellman 训练中的后继枚举仍用完整的 18 个动作。
4. 两个前沿找到共同置换后，取正向起点到交汇点的路径，再拼上反向路径的倒序逆动作，之后对原始状态逐步回放验证。权重、有限预算、批量展开和首次相遇都会影响解的长度，结果提供可行路径，最短性需要另外验证。

这里有两个容易混淆的「节点」。搜索节点代表一个具体魔方状态，可能访问成千上万个。MaleCNS 节点代表估值模型内部的固定神经元单元，XL 每个样本使用同一组 4,096 个。搜索有时间或扩展上限，网络内部的 12 轮指同一次估值传播。 [置换、相对状态与双向实现](../src/malecns_cube/bidirectional_search.py)

同样要区分**打乱序列长度、真实最短距离、搜索返回的解长**。例如 `R R` 生成长度是 2，真实最短距离为 1，合法搜索结果还取决于算法。固定中心三阶魔方在 HTM 下的最大最短距离是 20，所以 5,000 次打乱描述的是状态如何生成。项目报告的平均解长超过 20 是因为返回路径允许绕路。 [HTM 直径原论文](https://doi.org/10.1137/120867366)

## 八、数据隔离与如何读结果

| 证据 | 它回答什么 | 本地结果 |
|---|---|---|
| 小图消融与对照 | 固定训练和搜索口径下，训练内部循环参数、重连边或更换 MLP 会怎样 | 三种子微平均 MAE 为真实图 0.3509、冻结图 0.5275、重连图 0.3380、MLP 0.3245。所有训练模型在同一批 12 个浅层状态上都完成复原，零启发式为 9/12。 [对照报告](../runs/real-benchmark/REPORT.md) |
| 宽端口浅层测试 | 保留状态上的精确 HTM 距离误差是多少 | 62,165 个状态，测试 MAE 0.2603、RMSE 0.3982。 [逐深度测试](../runs/xl-wide-value/test-selected.json) |
| 宽端口开发集 | 用多少搜索权重、部署哪个检查点 | 种子 4212 的 48 个状态上选了第 9,000 步和权重 15。该组合完成 48/48。 [候选比较](../runs/xl-wide-value/dev-weight-selection.json) |
| 宽端口最终求解验收 | 选定组合在独立生成套件中能否找到通过回放的可行路径 | 种子 4215，8 种打乱长度各 10 个，80/80 合法复原。每例 60 秒和 200,000 次扩展上限，中位耗时约 5.60 秒，平均解长 30.45。 [验收报告](../runs/xl-wide-value/arbitrary-scramble-acceptance.json) · [样本及生成协议](../runs/xl-wide-value/arbitrary-scramble-acceptance.suite.json) |

小图对照支持「在该小图实验里，允许训练内部参数的真实图比冻结版本的浅层误差小」。重连和 MLP 的总体误差更小，且宽端口验收没有配套同规模对照，所以从这两类证据都不能推出真实拓扑有独特优势。对 80/80 的恰当说法是「在指定样本、检查点和预算下全部解出」。它的范围由采样协议和预算限定。 [早期对照实验](REAL_EXPERIMENTS.md) · [最终验收协议](../runs/xl-wide-value/arbitrary-scramble-acceptance.json)

实现的隔离分几层。首先，精确样本按实际状态去重划分，训练只读取训练索引，`evaluate` 核对数据内容和划分的 SHA-256。其次，Bellman 随机采样拒绝父状态或任一后继命中浅层验证/测试、固定搜索验证禁集的候选。最后，采用 `--validation-manifest` 的验收构造时排除完整精确数据集和训练搜索验证套件的父、子状态。当前宽端口验收 JSON 写明了这些排除范围。仓库没有逐个存下所有在线 Bellman 采样状态，验收集的独立性应按已有协议与指纹解读。 [精确数据指纹](../src/malecns_cube/dataset.py) · [Bellman 隔离](../src/malecns_cube/value_iteration.py) · [验收集生成](../src/malecns_cube/evaluate_search.py)

### 从一条验收记录追到当前权重和真实结果

下面是对历史记录的只读核验。先核对部署权重的文件 SHA-256，再把每一例的 `scramble` 从复原态正向执行，核对生成的 54 字节及其 SHA-256。最后从该状态执行返回的 `moves`，独立检查是否恢复。这样能查出错误状态、错误路径或报告绑定了另一份权重。单独复核回放不需要 GPU，也不重新计算原有搜索耗时。

```python
import hashlib
import json
from pathlib import Path
from statistics import median

from malecns_cube.cube import SOLVED, apply_moves, is_solved

report_path = Path("runs/xl-wide-value/arbitrary-scramble-acceptance.json")
report = json.loads(report_path.read_text(encoding="utf-8"))
model_path = Path("models/malecns-cube-xl.pt")
with model_path.open("rb") as stream:
    actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
assert actual_hash == report["checkpoint_sha256"]

verified = 0
for row in report["results"]:
    initial = apply_moves(SOLVED, row["scramble"])
    assert initial.tobytes().hex() == row["state_hex"]
    assert hashlib.sha256(initial.tobytes()).hexdigest() == row["state_sha256"]
    if row["solved"]:
        assert is_solved(apply_moves(initial, row["moves"]))
        verified += 1
assert verified == report["solved"]
print("回放复原", f"{verified}/{len(report['results'])}")
print("历史中位搜索秒数", round(median(row["seconds"] for row in report["results"]), 2))
```

要观察一例的实际搜索，可以取其中一条记录的 `scramble`，在 CLI 中显式指定该报告的 `--checkpoint`、`--search-strategy`、`--heuristic-weight`、`--expansion-batch-size` 和两项预算。历史路径长度、重新搜索的路径长度和原始打乱长度可能都不同，只要实际回放能复原就达到这次验收的成功判定。 [逐例验收记录](../runs/xl-wide-value/arbitrary-scramble-acceptance.json) · [模型卡](../models/malecns-cube-xl.json)

### 在同一批开发状态上比较两个搜索权重

先固定模型、搜索策略、批量和预算，再把同一行状态交给两个权重。下例用开发集头两条记录和短预算验证程序，`auto` 优先使用 CUDA。`evaluate_search_sample` 会把成功结果回放一遍。正式比较可以将 `rows` 换为 `[row for row in dev if row["sample"] < 8]`，设置 60 秒、20 万次扩展和 CUDA，形成每个权重各 48 例的配对比较。 [固定状态清单](../runs/xl-development/manifest.json) · [宽端口候选比较](../runs/xl-wide-value/dev-weight-selection.json) · [单样本搜索验收](../src/malecns_cube/search_validation.py)

```python
import json
from pathlib import Path

from malecns_cube.search_validation import evaluate_search_sample
from malecns_cube.train import load_checkpoint

path = Path("runs/xl-development/manifest.json")
dev = json.loads(path.read_text(encoding="utf-8"))["development"]["samples"]
rows = dev[:2]
model, device, _ = load_checkpoint("models/malecns-cube-xl.pt", "auto")
for weight in (15.0, 18.0):
    budget = dict(max_seconds=3.0, max_expansions=5000,
                  expansion_batch_size=128, heuristic_weight=weight)
    print("权重", weight)
    for row in rows:
        result = evaluate_search_sample(model, device, row, budget, "bidirectional")
        print(row["state_sha256"][:12], result["solved"], result["expanded"],
              len(result["moves"]), result["reason"])
```

分析时先比较同源状态上的成功数，再在双方都解出的样本上比较扩展数、步数和耗时。单看成功子集的平均耗时容易把两个不同子集混在一起。做检查点比较可以在外层加载两个候选权重文件，仍使用相同的 `rows`。选定组合后才进入正式验收。 [开发集筛选记录](../runs/xl-wide-value/dev-weight-selection.json)

### 按历史协议复跑搜索

课程报告另有两项可独立复核的实验。浅层审计会重新计算有符号误差、逐层误差和后继排序，并用两侧各 5 层的 BFS 核验 10 步档的真实最短距离。配对实验在随另一种子生成的 24 个状态上固定同一套双向搜索，比较部署 XL 估值与零启发式。两组分别复原 19 例和 0 例，均以 20,000 次扩展为上限。这能回答估值有没有提供可用信息。要判断连接组结构相比 MLP 的作用，还需相同规模的结构对照。 [距离与路径审计](../runs/course-metrics-audit.json) · [成对搜索结果](../runs/course-heuristic-control.json)

```powershell
.\.venv\python.exe -X utf8 scripts\audit_course_metrics.py --device cuda --compare-stages
.\.venv\python.exe -X utf8 scripts\compare_course_heuristics.py `
  --device cuda --output runs/guide-eval/paired-heuristics-4227.json
```

下面命令按历史发布预算重跑 80 例，并把结果保存到新位置。选用 CPU 时性能会随设备改变，时间上限相同也可能得到不同的复原数。若只是检查管线，可从本手册第一节短样例开始，再执行完整验收。

```powershell
.\scripts\run.ps1 evaluate-search `
  --checkpoint models/malecns-cube-xl.pt --dataset data/processed/shallow-depth5.npz `
  --validation-manifest runs/xl-wide-value/manifest.json --search-strategy bidirectional `
  --depths 10 14 20 25 30 100 1000 5000 --samples-per-depth 10 --seed 4215 `
  --max-seconds 60 --max-expansions 200000 --heuristic-weight 15 --expansion-batch-size 128 `
  --device cuda --output runs/guide-eval/xl-acceptance-4215.json
```

## 九、具身界面显示了什么

具身版网页把解剖点云、网络端口与轨迹画在同一个画面上。项目已有 `malecns_anatomy.npz`，保存用于渲染的采样背景点和模型点坐标。`/api/anatomy` 返回背景点阵、与图节点对应的绘图位置、端口类型及部分结构边。当定位不到 body ID 时坐标可回退到示意位置，`matched_real_coords` 给出实际匹配数。可见线条从部分强连接中选出，需要全量图时使用 `graph.sources` 和 `graph.targets`。 [解剖资源与点阵编码](../src/malecns_cube/anatomy.py) · [具身界面](../src/malecns_cube/embodied.html)

在线求解的高亮取自搜索前沿抽样。回放轨迹则对动作序列经过的状态重新调用 `trace_states`。后端会抽取传播阶段、按角色标准化、选高亮节点并量化振幅，画面中的闪动表达的是人工网络估值时的活动变化。按模型读取的 `waves` 是更接近原始计算的数值。整个系统的训练和部署计算使用连接组子图，解剖点云主要服务于可视化。 [在线状态抽样](../src/malecns_cube/app.py) · [轨迹显示算法](../src/malecns_cube/anatomy.py)

## 十、出现问题时先看哪里

| 现象 | 检查方法 |
|---|---|
| 网页加载的是旧型号 | 看 `/api/status` 的 `model.checkpoint`、`nodes`、`ports`、`device`，再核实是否有 XL 的 `.pt`。也可给 `start.ps1` 显式传 `-Checkpoint`。 |
| 命令行输出 `zero (uniform-cost; no trained network)` | 为 `solve` 传 `--checkpoint models/malecns-cube-xl.pt`，检查 `heuristic` 字段。 |
| `ModuleNotFoundError: malecns_cube` | 先用 `run.ps1 doctor` 确认解释器路径。直接执行 Python 示例时，在同一虚拟环境运行 `python -m pip install -e .`，或为当前会话把项目 `src` 放进 `PYTHONPATH`。 |
| `cuda` 不可用 | 查 `doctor` 的 `torch` 版本和 `cuda`，先用 `--device cpu` 试 1–3 步打乱。全套历史搜索数字来自对应记录中的设备。 |
| 找不到 `.npz` 或 Feather | 新 checkout 需要确认本地数据文件是否随工作区一起提供。推理用 `.pt`，本地读图用子图 `.npz` 或 `.pt`，重新构图需要原始三表和 `pyarrow`。 |
| 时间或扩展预算耗尽 | 查看 `reason`、`expanded` 和 `seconds`。先核对预算、模型、策略、硬件，再固定打乱状态重跑。搜索失败表示本轮预算下没有拿到可行路径。 |
| `Evaluation dataset differs` 或 `Evaluation split differs` | 对照模型卡的两类指纹，使用相同深度、种子和数据生成实现。两类指纹分别检查内容与划分。 |
| 已有训练目录或导出目标 | 单次试验用新 `--output`。恢复训练依赖同一运行目录和完整 `last.pt`。 |
| 勘误与代码检查 | 先执行 `.\scripts\run.ps1 test`，再针对 `tests/test_models.py`、`tests/test_bidirectional_search.py`、`tests/test_value_iteration.py` 或 `tests/test_app.py` 查看具体约定。 [测试目录](../tests/) |

如果准备答辩，可以顺着「三步打乱 → Python 批量估值 → 查一个真实 body ID 及其权重 → 输出一轮梯度 → 查看搜索和回放结果」做一次演示。读源码时按 `cube.py → dataset.py → graph.py → models.py → train.py → value_iteration.py → bidirectional_search.py → app.py` 的顺序走。最后拿 [数据清单](../data/raw/download-manifest.json)、[最终模型卡](../models/malecns-cube-xl.json)、[训练清单](../runs/xl-wide-value/manifest.json) 和 [最终验收](../runs/xl-wide-value/arbitrary-scramble-acceptance.json) 对齐数据、权重、配置与结论。
