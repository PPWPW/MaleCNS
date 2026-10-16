# 第二次扩容训练记录：4096 节点 MaleCNS

记录日期：2026-10-13。本轮目标是提高较深和充分打乱状态的复原能力，继续采用 **真实 MaleCNS 网络估值＋有预算限制的搜索**。不接入传统求解器兜底，不新增算法对照。任意合法状态均可作为目标输入，但训练和有限搜索预算不能保证全部状态成功，也不保证最短解。

## 当前状态

4096 节点价值迭代已正常完成 **60,000 次更新**，耗时 **17,424.24 秒，约 4 小时 50 分钟**，训练会话 `12770` 已结束。配置是 [connectome-xl-value.toml](../configs/connectome-xl-value.toml)，控制台日志为 [xl-value-console.log](../runs/xl-value-console.log)，程序终态为 [summary.json](../runs/xl-value/summary.json)。最佳搜索权重在第 **5,000 步**，固定单向搜索验证 **8/24**；最后第 60,000 步仍为 **8/24**，浅层验证 MAE 为 **0.2804591**。详细结果、诊断与下一轮方案见 [结果分析](XL_RESULTS_AND_PLAN.md)。

原有 **2048 节点已训练模型** `models/malecns-cube-large.pt` 仍是当前默认可加载的部署权重。新的 `models/malecns-cube-xl.pt` 尚未导出。默认应用的查找顺序已把该 XL 路径放在首位；它不存在时仍会选择已有 large 模型。本轮没有覆盖 large 模型或原来的 `models/malecns-cube.pt`。本次分析末尾复核时，<http://127.0.0.1:8765> 没有服务响应，运行 `scripts/start.ps1` 可重新启动。

## 扩容后的真实网络

| 项目 | 本轮设置 |
|---|---:|
| 数据来源 | 真实 MaleCNS v1.0 原图子图 |
| 节点 | 4,096 |
| 真实连接 | 396,317 |
| 可训练参数 | 1,001,630 |
| 输入/输出端口 | 各 128，保留原神经元 body ID |
| 内部更新 | 12 次 |
| 输入/读出隐藏宽度 | 各 1,024 |
| 图传播实现 | dense |

这里的 `dense` 是矩阵计算实现，内部非真实连接位置仍为零，不增加图外连接。网络仍使用真实连接拓扑与固定符号，不等于完整 MaleCNS 连接组或生物动力学模拟。

初始化链路是 `models/malecns-cube-large.pt` → `expand-model` → `runs/xl-initialization/model.pt`。扩容保留旧 2,048 个节点、141,849 条边、端口 body ID、节点参数及旧边有效权重；因新图归一化变化，对旧边幅值进行补偿，记录的最大绝对误差为 **1.1920928955078125×10⁻⁷**。新增 **254,468** 条真实边，初始 `edge_logscale=-2`。这不是对整个网络函数相等的保证：新增图活动和适配层变化需要真实优化及重新验证。

初始化卡 [model.json](../runs/xl-initialization/model.json) 保存 `expansion_provenance`，包含旧检查点、原/目标图指纹、保留与新增连接数量及误差。扩容初始化标记 `expansion_untrained=True`；训练第 0 步的候选也保留该标记，只有实际执行优化后才成为 `False`。初始化和第 0 步权重不能导出为部署模型，应用也会拒绝它们。训练检查点、交付权重和模型卡继续保留扩容来源信息。

## 本轮训练协议

精确锚点数据为 `data/processed/shallow-depth5.npz`：BFS 深度 0～5，共 621,649 个不重复状态，训练 497,319、验证 62,165、测试 62,165。动作度量为 HTM，顺转、逆转和半转都算一步。数据与划分指纹写入 [训练 manifest](../runs/xl-value/manifest.json)。

| 训练参数 | 值 |
|---|---:|
| 总更新预算 | 60,000 |
| 训练种子 | 44 |
| 批次 | 256 |
| 学习率 | 0.00005 |
| 精确锚点比例 | 0.25 |
| 目标网络同步间隔 | 250 次更新 |
| 浅层验证与恢复保存间隔 | 1,000 次更新 |
| 后继目标推理分块 | 1,024 |
| 梯度范数上限 | 1.0 |
| 随机打乱采样上限 | 6 起步，每 500 次更新增加 1，达到 30 后保持 |

采样上限约在第 12,000 步达到 30。随机打乱长度用于生成状态，不作为最短距离标签。Bellman 目标为复原态 0，其他状态为 `1 + min_a h_target(T(s,a))`；所有 18 个动作均参与目标计算。目标网络不参与梯度更新，每批混入精确训练锚点。浅层验证/测试状态以及深层验证状态的父状态和全部后继会被排除出相应训练输入，隔离规则与固定样本写入 manifest。

深层搜索验证固定种子为 **4207**，打乱长度 **10、14、20、25、30、100** 各 4 个状态，共 24 个；第 0 步记录起点，随后每 5,000 步及结束时验证。每个状态限 15 秒、100,000 次扩展，启发式权重 5，扩展批次 32。`best-search.pt` 按验证复原数量优先选择，再依次考虑成功样本生成长度总和、成功解长度、扩展数和精确验证误差。`best.pt` 则按浅层 MAE 选择；二者用途不同，不能把浅层误差改善直接解释为深层复原改善。

已完成训练始终使用单向搜索，以上 **15 秒/100,000 次扩展/批次 32** 用于选模型。未来开发验证、最终独立验收和 XL 服务计划使用 **双向搜索、60 秒/200,000 次总扩展/批次 128**，是另一套策略与预算。先重新做与服务一致的开发验证，再选定最终检查点；两套结果必须分别标注。

## 资源校准

[xl-resource-profile.json](../runs/xl-resource-profile.json) 的短计时记录显示平均每次价值更新 **0.1976667 秒**，PyTorch 峰值分配显存 **382.56 MiB**，预留显存约 420 MiB，损失为有限值。此记录是硬件校准，不是训练收敛或求解能力结果。

训练实际总耗时 **4.84 小时**，其中固定深层搜索验证合计 **3,672.03 秒，约 61 分钟**；其余训练、采样、浅层评估和保存合计约 3.82 小时。整轮 PyTorch 峰值分配显存 **382.53 MiB**。启动前按更新校准估算的纯更新约 3.3 小时、总预算 4～5 小时，与实际量级相符；它不构成任意打乱成功率的保证。显存记录也不包含 CUDA 驱动等全部占用。

最终 70 个状态的独立验收另计；按每个状态最多 60 秒，搜索时间预算合计约 **70 分钟**，记录与调度还会产生额外开销，不包含在上述训练估算内。

## 复现、进度与恢复

以下是本轮已完成流程的历史复现命令。已有初始化/训练文件受覆盖保护；复现应使用不存在的输出目录，并同步配置中的初始化和输出路径，不覆盖当前初始化或旧部署权重。下一轮将调整目标拟合协议，不能直接恢复此配置来冒充新的训练方法。

```powershell
Set-Location D:\MaleCNS
.\scripts\run.ps1 expand-model --checkpoint models/malecns-cube-large.pt --graph data/processed/malecns-4096.npz --encoder-hidden 1024 --readout-hidden 1024 --new-edge-logscale -2 --output runs/xl-initialization/model.pt
.\scripts\run.ps1 train-value --config configs/connectome-xl-value.toml
```

查看最新已记录进度，不调用模型、不占用 GPU：

```powershell
Get-Content -LiteralPath runs\xl-value-console.log -Tail 5
Get-Content -LiteralPath runs\xl-value\metrics.jsonl -Tail 5
Get-Content -LiteralPath runs\xl-value\manifest.json -Raw | ConvertFrom-Json | Select-Object device, requested_steps
```

日志按验证/保存间隔更新。`last.pt` 现为第 60,000 步恢复点，包含在线网络、目标网络、Adam、随机状态和已提交的最佳模型快照；`best-search.pt` 为第 5,000 步，`best.pt` 为第 60,000 步。程序已正常写出终态摘要。第 0 步结果仍是未训练初始化测点，不能作为优化后的模型交付。

中断后，如果已完成步数小于 60,000，从同一目录恢复到该总预算：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-xl-value.toml --output runs/xl-value --resume runs/xl-value/last.pt --steps 60000
```

若单纯按旧协议续训，总预算必须大于已完成 60,000 步，例如下列历史操作方式；**当前推荐先按结果报告改进训练信号，不直接追加 60,000 步**：

```powershell
.\scripts\run.ps1 train-value --config configs/connectome-xl-value.toml --output runs/xl-value --resume runs/xl-value/last.pt --steps 120000
```

`--steps` 是累计总步数，不是追加次数。恢复保持原数据、划分、图、种子与训练协议；不用重新运行扩容，不用初始化文件替代恢复文件，不用 `--force` 覆盖源权重。

## 独立验收与计划部署

最终独立验收预先固定种子 **4211**，打乱长度 **10、14、20、25、30、100、1000** 各 10 个，共 70 个状态。每个状态使用 **双向搜索、60 秒、200,000 次总扩展、启发式权重 5、扩展批次 128**。该验收尚未运行，应先完成新开发验证与候选选择。通过 manifest 排除浅层数据和用于选模型的深层验证样本及其后继；下一轮还应把新增开发集合纳入排除规则。最终测试结果用于报告，不用于反复选模型。下面命令展示现有源检查点的评估方式，正式验收时必须换成已选定的唯一候选及包含完整排除集合的 manifest：

```powershell
.\scripts\run.ps1 evaluate-search --checkpoint runs/xl-value/best-search.pt --dataset data/processed/shallow-depth5.npz --device auto --depths 10 14 20 25 30 100 1000 --samples-per-depth 10 --seed 4211 --max-seconds 60 --max-expansions 200000 --heuristic-weight 5 --expansion-batch-size 128 --search-strategy bidirectional --validation-manifest runs/xl-value/manifest.json --output runs/xl-search-acceptance.json
```

100 或 1000 次打乱表示生成长度，不表示最短距离；这种随机走动也不等于严格均匀采样全部合法状态。报告应逐组记录实际复原数、解长度、扩展数、耗时与失败原因。充分打乱样本全部成功也只是有限测试证据，不是全状态成功保证。

计划发布前检查 `best-search.pt` 的实际优化步数大于 0、没有未训练标记、深层验证确有改善，并完成独立求解与页面回放验收。第 0 步候选即使暂时排名最好也不能发布。满足条件后才执行：

```powershell
.\scripts\run.ps1 export-model --checkpoint runs/xl-value/best-search.pt --output models/malecns-cube-xl.pt
.\scripts\start.ps1
```

本轮尚未执行上述导出。首次导出无需 `--force`；若以后明确更新已有 XL 部署文件，`--force` 仅覆盖 XL 权重和同名模型卡。始终保留 `models/malecns-cube-large.pt`、`models/malecns-cube.pt` 以及训练源文件。更新后重启服务，确认实际来源、4,096 节点与 396,317 条边，再记录真实求解结果。

应用对至少 4,096 节点的模型默认使用双向搜索、60 秒、200,000 次总扩展、权重 5、扩展批次 128。两个方向都调用同一 MaleCNS，使用相对状态估值；相遇后拼接路径并完整检查复原，不使用传统求解器。双向搜索不保证更快或得到最短解。这是服务预设，不是已完成的 XL 页面验收。原有 2,048 节点模型保持单向、15 秒、100,000 次扩展、批次 32；256 节点模型保持单向、15 秒、20,000 次扩展、批次 1。

## 依据与结果状态

DeepCubeA 使用近似价值迭代学习目标距离，并将估值用于加权 A*；原文设置魔方训练采样上限 **K=30**，用从目标态随机转动 **1000～10000** 次生成的 1000 个测试状态检验泛化。这支持“训练较短生成序列、另测充分打乱状态”的实验思路；本项目使用连接组约束结构、不同动作度量和训练/搜索预算，不能继承原文的 100% 测试成功结论。[DeepCubeA 原始论文（作者官方 PDF，Results 与 Methods）](https://deepcube.ics.uci.edu/static/files/SolvingTheRubiksCubeWithDeepReinforcementLearningAndSearch_Final.pdf)

双向搜索与集成完成后，当前已通过 **115 项代码测试**，日志见 [xl-bidirectional-tests.log](../runs/xl-bidirectional-tests.log)。此前 102 项测试、6 项默认模型优先级测试与 13 项服务预算测试的日志仍保留。代码测试不替代真实训练或独立求解验收。

服务预算更新后的 **13 项应用测试**已通过，包含 4,095/4,096 节点阈值检查，见 [xl-app-final-tests.log](../runs/xl-app-final-tests.log)。

第 **0 步**初始化测点在固定 4207 验证集、**15 秒/100,000 次扩展/权重 5/批次 32** 下复原 **5/24**：

| 生成打乱长度 | 复原数 |
|---:|---:|
| 10 | 2/4 |
| 14 | 1/4 |
| 20 | 0/4 |
| 25 | 0/4 |
| 30 | 1/4 |
| 100 | 1/4 |

这来自旧模型权重迁移后的初值，尚未执行本轮优化，不是新的学习成果，也未部署。不能把 5/24 称为 60 秒服务预算下的结果，更不能当作最终独立验收成绩。

| 结果项 | 当前记录 |
|---|---|
| 60,000 步训练终态 | 已完成，17,424.24 秒；浅层 MAE 0.2804591 |
| 最佳已训练搜索步数及深层复原数 | 第 5,000 步，8/24，单向 15 秒/100k/批次 32 |
| 最后权重的深层复原数 | 第 60,000 步，8/24，同一旧单向协议 |
| 新双向开发验证 | 尚未运行，下一轮先固定协议并验证候选 |
| 独立 70 状态验收 | 尚未运行，不填写成功率 |
| XL 交付模型与页面验收 | 尚未导出，默认部署权重仍是 large 模型；8765 服务当前未运行 |

完整逐组结果、验证诊断和分阶段方案见 [XL_RESULTS_AND_PLAN.md](XL_RESULTS_AND_PLAN.md)。本次分析没有开启新训练、运行最终验收或发布 XL 模型。
