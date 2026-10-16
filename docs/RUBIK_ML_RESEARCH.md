# 魔方求解的机器学习策略：文献与实验路线

检索与核对日期：2026-10-12（Asia/Shanghai）。

本材料整理 15 项核心研究，另附步数定义、传统算法与作者代码入口。以原始论文、正式会议/期刊页面、作者网站及作者仓库为依据；区分论文报告、本文分析和拟议实验。检索覆盖三阶、高阶及二阶验证任务，以虚拟魔方的路径求解为主。本文没有重跑外部论文实验，也不将检索到的最好成绩宣称为所有条件下的当前最优。

配套引用文件：[rubik_ml_references.bib](rubik_ml_references.bib)。

## 1. 对当前项目最有用的判断

**优先研究“学习式启发函数 + 搜索”，并用自监督动作预测作为另一条独立基线。** DeepCubeA、EfficientCube 与 CayleyPy 分别代表 Bellman 更新、逆向动作分类和随机游走距离代理三种训练信号；它们都依赖搜索取得强结果。[DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z)、[EfficientCube](https://arxiv.org/pdf/2106.03157)、[CayleyPy 正式版](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)

结合本地项目的判断是：先把浅层精确监督扩展为可持续生成数据的训练方式，再比较拓扑。训练目标、网络结构和搜索预算是三个独立变量；一次全部更换，就难以解释进步来自哪里。

当前工作区的依据见 [README](../README.md)、[真实实验记录](REAL_EXPERIMENTS.md)、[模型](../src/malecns_cube/models.py)和[搜索器](../src/malecns_cube/search.py)：

- 现有任务采用 HTM、18 个动作，训练标签来自深度 4 内的 BFS 精确距离。
- 真实 MaleCNS 图、冻结图、重连图和 MLP 已作对照；现有结果尚不支持真实拓扑优于普通网络。
- 当前搜索每次取出一个节点，将该节点的新后继批量估值；这与一次取出多个 OPEN 节点的完整 BWAS 不同。
- 四步以内、少量测试状态的复原率不足以判断充分打乱的三阶魔方能力。

## 2. 先统一任务定义

### 2.1 HTM、QTM 与高阶任务口径

| 口径 | 动作与代价 | 比较时的要求 |
|---|---|---|
| HTM，面转动步数 | 六面各顺转、逆转、半转，共 18 个动作；半转算一步 | 本项目当前口径 |
| QTM，四分之一转步数 | 六面各顺转、逆转，共 12 个基本动作；半转算两步 | DeepCube/DeepCubeA 的主要三阶结果口径 |
| UQTM | CayleyPy 对 Santa 2023 中相关任务的命名，包含中心/角块固定方式差异 | 不直接当成标准 HTM 或标准 QTM |

标准三阶魔方的最大最短距离分别是 HTM 20、QTM 26；这是所有状态的上界，不能据此说每个状态的最优解都长 20 或 26 步。[HTM 原始项目](https://www.cube20.org/)、[QTM 原始项目](https://www.cube20.org/qtm/)。UQTM 的解释见 CayleyPy 正式论文 Table 1 前的说明。[正式论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/fb82011040977c7712409fbdb5456647-Paper-Conference.pdf)

### 2.2 五种标签不能混用

| 信号 | 符号 | 它实际表示什么 |
|---|---|---|
| 精确最短距离 | d*(s) | 在指定动作和代价下的最优距离 |
| 抽象问题距离 | h_PDB(s) | PDB 中子问题的精确距离；通常是完整问题的下界 |
| 随机打乱长度 | k | 已知的一条路径长度；可逆、单位代价时 d*(s) ≤ k |
| 学到的值函数 | hθ(s) | 剩余代价估计；可能高估，也可能低估 |
| 逆向动作标签 | a⁻¹ | 把本次轨迹最后一步撤销的动作；不一定是最优动作 |

这里关于 k 的不等式直接来自路径定义：既然逆转已知打乱序列可以复原，最短路径就不会更长。即便去掉立即逆转，仍可能存在更长的环路和捷径。因此，“防止相邻动作抵消”不能把 k 变成精确标签。

## 3. 策略地图

| 路线 | 网络学什么 | 数据/目标来源 | 推理方式 | 对 MaleCNS 的适配判断 |
|---|---|---|---|---|
| 精确监督/PDB 蒸馏 | 距离或距离类别 | BFS、精确求解器、PDB | A*/IDA* | 易接入；精确标签成本限制扩展 |
| 近似价值迭代 | 剩余代价 | 目标态随机游走 + Bellman 自举 | BWAS | 现有标量输出可继续使用，优先 |
| 策略与价值联合学习 | 动作概率 + 价值 | 局部搜索产生目标 | MCTS | 需多头输出和新的搜索，优先级较后 |
| 自监督逆向动作 | 最后一步的逆动作概率 | 随机游走自动产生标签 | 概率引导束搜索 | 数据便宜，是有价值的独立基线 |
| 距离代理回归 | 游走长度的统计代理 | 随机游走 | 按代理分数束搜索 | 能保留标量输出；需明确非精确距离 |
| Q 值与延迟生成 | 各动作的后续总代价 | Q-learning | Q* | 适合动作空间扩大后的研究 |
| 离散世界模型 | 潜在状态、转移、目标条件值 | 观测与交互 | 潜在空间搜索 | 当前精确状态和转移已知，收益待论证 |
| PPO 与学习式奖励 | 直接动作策略 | 状态对代价估计提供稠密奖励 | 策略执行 | 二阶证据较明确；三阶迁移待验证 |
| 低高估启发函数 | 保守的距离估计 | PDB/非对称损失/校准 | A*/IDA* | 用于研究最优性，不能只看平均误差 |

本表是对下列文献的综合归纳；最后一列为针对当前代码的设计判断，不是论文对连接组网络的实验结论。

## 4. 核心文献卡片

### S01. Korf：PDB + IDA*（AAAI 1997，传统基准）

**Finding Optimal Solutions to Rubik’s Cube Using Pattern Databases**，Richard E. Korf。

以角块、部分棱块构建抽象状态的精确距离表，提供不会高估的启发函数，再用 IDA* 求最优解。它说明学习方法应与可验证的搜索基准比较；也说明 PDB 的标签是抽象距离，不能冒充完整状态的真实距离。[原始论文](https://www.cs.princeton.edu/courses/archive/fall06/cos402/papers/korfrubik.pdf)

### S02. DeepCube / Autodidactic Iteration（2018 预印本，ICLR 2019）

**Solving the Rubik’s Cube with Approximate Policy Iteration**，McAleer、Agostinelli、Shmakov、Baldi；预印本题为 **Solving the Rubik’s Cube Without Human Knowledge**。

从复原态打乱生成数据，用一步局部搜索与当前网络生成策略/价值目标，然后结合 MCTS。预印本报告随机测试样本全部复原，中位解长 30 个 QTM 动作。意义是通过靠近目标的样本传播学习信号；成绩属于网络与搜索的组合。[原文](https://arxiv.org/pdf/1805.07470)、[作者的 ICLR 2019 记录](https://research.cec.sc.edu/foresta/publications/solving-rubik-s-cube-approximate-policy-iteration)

### S03. DeepCubeA（Nature Machine Intelligence 2019）

**Solving the Rubik’s cube with deep reinforcement learning and search**，Agostinelli 等。

从目标态生成 1～30 步随机打乱状态，以目标网络生成单步 Bellman 标签，学习 cost-to-go，结合批量加权 A*。原始三阶测试的复原率为 100%、最优率 60.3%。论文训练见到 100 亿样本，用多个 GPU，报告训练 36 小时；不能按小型浅层实验理解其训练规模。[论文](https://www.nature.com/articles/s42256-019-0070-z)、[作者全文](https://deepcube.ics.uci.edu/static/files/SolvingTheRubiksCubeWithDeepReinforcementLearningAndSearch_Final.pdf)

作者现在提供 Python 3/PyTorch 版本；README 明确说明部分超参数与原论文不同。复现时须固定版本。[作者代码](https://github.com/forestagostinelli/DeepCubeA)

### S04. DeepCubeAQ / Q*（2021 预印本）

**A* Search Without Expansions: Learning Heuristic Functions with Deep Q-Networks**，Agostinelli、Shmakov、McAleer、Fox、Baldi。

一次前向输出所有动作的代价估计，队列中保存状态与动作组合，延迟生成具体后继，减轻大动作空间的计算和内存成本。论文在包含大量组合动作的魔方任务上报告相对 A* 的明显加速。宏动作的代价定义改变了优化问题，不能把宏动作数直接当普通魔方步数。[论文](https://arxiv.org/abs/2102.04518)

### S05. EfficientCube / AlphaCube（TMLR 2023）

**Self-Supervision is All You Need for Solving Rubik’s Cube**，Kyo Takano。

随机打乱后预测最后一步，求解时应用其逆动作；交叉熵训练，束搜索按路径累计概率选候选。QTM 的 1,000 状态实验、束宽 2¹⁸，报告均长 21.26、最优率 69.6%。Table 1 的时间同时含归一化值和实际时间，应阅读表注。AlphaCube 另提供 HTM 模型。[全文，§4–5/Table 1](https://arxiv.org/pdf/2106.03157)、[作者仓库](https://github.com/kyo-takano/efficientcube)

### S06. DeepCubeAI（RLC / Reinforcement Learning Journal 2024）

**Learning Discrete World Models for Heuristic Search**，Forest Agostinelli、Misagh Soltani。

从像素观测学离散二进制潜在状态、转移模型和目标条件启发函数，在潜在空间搜索。实验覆盖像素魔方等任务，报告各领域测试复原率超过 99%。离散表示便于去重，缓解多步转移误差累积。对于转移已精确实现的本项目，新增世界模型是否值得，属于待验证问题。[论文页面](https://rlj.cs.umass.edu/2024/papers/Paper225.html)、[作者代码](https://github.com/misaghsoltani/DeepCubeAI)

### S07. ChaseNet + PPO（2024 预印本，二阶）

**Solving Rubik’s Cube Without Tricky Sampling**，Yicheng Lin、Siyu Liang。

先学任意状态对之间的轨迹长度代价代理，再用它向 PPO 提供稠密奖励；比较全连接与 sticker attention 架构。全文实验集中在 **2×2×2**，不能作为直接策略已解决充分打乱三阶的证据。该方法仍有学习式代价模块，不等于只有稀疏终局奖励的普通 PPO。[全文，§2–3](https://arxiv.org/html/2411.19583)

### S08. CayleyPy：距离代理 + 束搜索 + 集成（NeurIPS 2025）

正式题为 **A machine learning approach that beats Rubik’s cubes**，Chervov 等；预印本标题带 **Large**。

回归随机游走步数作为距离代理，配合 GPU 束搜索及模型集成。正式版 Table 1 报告三阶最优率 98.4%，条件是 26 个模型、每个约 400 万参数、束宽 2²⁴；这是较大的推理预算。四阶和五阶的短解结果对应 Santa 的 UQTM 任务。[正式论文，Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/fb82011040977c7712409fbdb5456647-Paper-Conference.pdf)

### S09. Cayley 图扩散模型（2025 预印本）

**Diffusion Models for Cayley Graphs**，Michael R. Douglas、Kit Fraser-Taliente。

把从目标出发的游走视为前向扩散，把返向导航视为逆过程；提出 reversed score 探索策略，提高较少被采样方向的探索概率，并实验比较魔方求解。它帮助理解逆向动作学习，也说明数据生成策略本身可以改进。该“扩散模型”与 S08 的“距离代理回归”是两种方法。[全文](https://arxiv.org/html/2503.05558)、[作者代码](https://github.com/kitft/GraphDiffusion)

### S10. LHBL：有限范围搜索生成 Bellman 目标（AAAI 2026）

**Beyond Single-Step Updates: Reinforcement Learning of Heuristics with Limited-Horizon Search**，Gal Hadar、Forest Agostinelli、Shahaf S. Shperberg。

从采样状态执行有限扩展预算搜索，使用到搜索前沿的路径代价与前沿估值生成目标，并训练搜索遇到的状态。实验包含三阶魔方，比较单步更新和不同搜索预算。它同时改变采样分布与目标生成，移植时应分别消融，不能把收益只归因于多步更新。[AAAI 论文页](https://ojs.aaai.org/index.php/AAAI/article/view/41023)、[全文](https://arxiv.org/pdf/2511.10264)、[作者代码](https://github.com/SPL-BGU/limited-horizon-bellman-learning)

### S11. CEA：学习低高估率的神经启发函数（ICLR 2026）

**Learning Admissible Heuristics for A*: Theory and Practice**，Ehsan Futuhi、Nathan R. Sturtevant。

提出 Cross-Entropy Admissibility 损失，在多个魔方 PDB 抽象上学习保守启发函数，并研究泛化与次优性界。正式版报告极低的高估率及优于同尺寸压缩 PDB 的引导能力。须区分“抽象状态上的验证”“近乎可采纳”和“完整魔方全部状态保证”，不能省略残余高估及定理假设。[ICLR 正式全文](https://webdocs.cs.ualberta.ca/~nathanst/papers/futuhi2026heuristiclearning.pdf)

### S12. 批量 IDA* / BTS（AAAI 2026）

**A Parallel CPU-GPU Framework for Batching Heuristic Operations in Depth-First Heuristic Search**，Futuhi、Sturtevant。

将多个 CPU 搜索分支并行推进，收集状态后交给 GPU 批量估值，使深度优先的 IDA*/BTS 也能使用神经启发函数。覆盖三阶魔方和 15-puzzle。作用是改变搜索执行效率；可采纳性和解质量仍依赖所用启发函数及搜索规则。[论文](https://ojs.aaai.org/index.php/AAAI/article/view/41019)

### S13. GPU-A*（SoCS 2026）

**GPU-Accelerated A* Search with Deep Neural Network Heuristics**，Misagh Soltani、Forest Agostinelli。

将 BWAS 的搜索部分也移到 GPU，减少 CPU/GPU 往返。正式页面报告约 12.03 倍加速；作者仓库说明实验为 100 个魔方状态、单张 H200，基准同样用 GPU 计算启发函数。这是执行层面的改进，不能直接预测 RTX 4060 的收益。[正式论文页](https://ojs.aaai.org/index.php/SOCS/article/view/43083)、[作者代码](https://github.com/misaghsoltani/GPUAStar)

### S14. 经验可采纳校准（2026-06 预印本，谨慎使用）

**Learning Empirically Admissible Neural Heuristics for Combinatorial Search**，Siddharth Sahay。

组合偏低 Bellman 目标、非对称损失和验证偏移；二阶实验报告比其解析基准减少最多 83% 的扩展节点。[全文](https://arxiv.org/html/2606.04860)

**本文独立核查发现校准论证有缺口。** §3.3 用打乱长度 d 计算 δ=max(h−d,0)，但 d 是 d* 的上界。例如 d=10、d*=4、h=8 时 δ=0，校准后仍高估。故该公式本身连验证集可采纳性都不能推出，更不能证明三阶全状态保证。数值成绩应视为作者报告，采用前需独立复现与核对精确距离。

### S15. 灵巧手复原魔方（2019，机器人背景）

**Solving Rubik’s Cube with a Robot Hand**，OpenAI / Akkaya 等。

研究通过自动域随机化与强化学习训练感知及灵巧操作。论文明确用 Kociemba 软件生成复原动作序列，学习系统负责执行子目标。因此它证明的是复杂机械操作能力，不是网络独立学会组合路径求解。[作者全文，§2](https://matthiasplappert.com/publications/2019_OpenAI_Rubiks-Cube.pdf)

## 5. 可以对照的成绩与不能省略的条件

下表摘录同一 DeepCubeA 三阶 1,000 状态测试集上的 **QTM** 成绩，用于理解预算与解质量的关系；不是统一硬件的速度排名。

| 方法 | 平均解长 | 最优率 | 关键条件/来源 |
|---|---:|---:|---|
| 精确 PDB 求解器 | 20.64 | 100% | EfficientCube Table 1 中的最优参照 |
| DeepCubeA 原论文结果 | 21.50 | 60.3% | EfficientCube Table 1 引用的原论文配置 |
| EfficientCube | 21.26 | 69.6% | 束宽 2¹⁸ |
| CayleyPy 单模型 | 21.14 | 75.4% | 10 层 ResMLP，束宽 2¹⁸ |
| CayleyPy 集成 | 20.67 | 98.4% | 26 个模型，束宽 2²⁴ |

来源：[EfficientCube Table 1](https://arxiv.org/pdf/2106.03157)、[CayleyPy 正式版 Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/fb82011040977c7712409fbdb5456647-Paper-Conference.pdf)。

版本核对记录：

- CayleyPy 正式版摘要报告求解约 25.6 倍、训练约 8.5 倍加速；早期 arXiv 页面为约 26 倍、18.5 倍。引用时采用正式版并保留比较条件。[正式摘要](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)、[预印本页面](https://arxiv.org/html/2502.13266)
- **正式版内部也有不一致**：Table 1 集成最优率为 98.4%，§4.1 文字仍写 97.6%。本表按 Table 1 摘录；未独立复现，不能自行消除这个差异。
- EfficientCube Table 1 的时间有按每节点速度归一化的比较和括号中的实际墙钟时间；两者不能混用。[原表与表注](https://arxiv.org/pdf/2106.03157)
- 仓库示例、演示网页、论文默认配置可能不同。报告时同时固定代码 commit、模型文件指纹、动作集合和搜索参数。

## 6. 可移植到本项目的训练目标

以下公式是用于设计后续实验的统一记法。符号中 sG 为复原态，T 为本地精确状态转移，θ− 为更新较慢的目标网络。它们描述候选路线，尚未在本次检索任务中实现。

### A. 保留精确监督作为锚点

浅层样本采用 L_exact=(hθ(s)−d*(s))²；可另比较 Huber、距离分类和更重惩罚高估的损失。精确锚点可以帮助训练判断尺度与终点条件，不证明深层泛化。

### B. DeepCubeA 型单步更新

```text
y(s) = 0                                      若 s = sG
y(s) = min_a [c(s,a) + hθ−(T(s,a))]            否则
L = mean((hθ(s) - stop_gradient(y(s)))²)
```

对应 S03。对当前 HTM 应使用 18 个动作及一致代价；不能直接导入 QTM 标签。目标态值应显式为零。后继可按 B×18 生成，再分块估值；这是计算组织建议，分块大小由实测显存决定。

### C. 自监督逆向动作

```text
s_k = T(s_(k-1), a_k)
标签 = inverse(a_k)
L = -log pθ(inverse(a_k) | s_k)
束搜索得分 = sum_t log pθ(a_t | s_t)
```

对应 S05。同一状态可由不同轨迹到达，最后一步标签可以不同；这是采样分布下的动作预测任务，并非逐状态唯一最优动作分类。为连接组模型增加动作输出头后，应与同样动作头的普通网络公平比较。

### D. 距离代理回归

```text
随机游走产生 (s_k, k)
L_proxy = mean((zθ(s_k) - k)²)
用 zθ 给束搜索候选排序
```

对应 S08。输出应命名为“游走距离代理”或“搜索分数”。若同时保留精确距离头，两个目标应分别记录损失和评估。

### E. 有限范围搜索自举

```text
y(s) = min_u [cost_of_local_path(s,u) + hθ−(u)]
u 属于本次有限搜索的可达前沿；遇到复原态使用 0。
```

对应 S10。扩展预算与搜索深度不同，必须记录实际生成/扩展量。建议分别测试“仅加入搜索访问状态”和“同时改变目标生成”，防止两种改动混淆。

## 7. 数据、表示和搜索的工程取舍

本节为结合文献和现有代码的设计建议。

### 7.1 数据生成与隔离

- 同时保留浅层精确集、不同长度游走集和独立充分打乱测试集。
- 在线游走可以持续供给数据；记录生成器、随机种子、动作约束和实际已见样本数。
- 先按实际状态去重，再划分；同一轨迹产生的高度相关状态不宜随机散落至多个集合。
- 若做魔方整体旋转增强，应联动颜色/坐标、目标态和动作标签，并防止同一对称轨道泄漏。是否采用对称规范化需提前固定。
- 打乱序列、搜索访问路径和教师解都属于不同数据来源；用于训练后须在报告中说明。

### 7.2 表示与容量

当前 54 色块 × 6 类 one-hot 为 324 维，保留它有利于先比较训练目标。cubie 表示可用角/棱位置与朝向表达状态，但改变输入会同时改变适配器，应另做消融。任意生成 54 个颜色值不能保证合法状态；优先用合法转动生成数据。

标量值头改动最小；动作头或 Q 头是新的任务输出。Transformer、图网络、稀疏循环网络都可作为结构候选，但本次材料没有找到“MaleCNS 拓扑天然适合魔方”的直接证据。

### 7.3 搜索预算与最优性

- 加权 A*、束搜索和 MCTS 的权衡不同；比较时同时报告时间、节点量、内存和解长。
- 标准写法 f=g+w·h 与 DeepCubeA 的 f=λg+h 在 λ>0 时满足 w=1/λ；本地 `heuristic_weight` 乘在 h 上，导入论文配置时须转换。
- 同一个网络提高束宽，也可能显著提高最优率。因此“模型更强”和“搜索更多”需要分开验证。
- 神经启发函数可能高估；搜索叫 A* 并不自动保证最优。保证还取决于可采纳性、重复状态处理、必要时重开节点以及终止规则。
- 采用大量 GPU 批量搜索前，应先分析本机时间花在编码、网络、后继生成还是队列维护；S12/S13 的加速不是增加网络精度。

## 8. 面向 MaleCNS 的建议实验顺序

这些是研究建议；本次仅整理材料。

| 优先级 | 实验 | 保持一致的条件 | 要回答的问题 |
|---|---|---|---|
| P0 | 冻结任务协议并扩大独立测试 | HTM 18 动作、数据划分、预算、路径验证 | 现有浅层结果能否稳定复现，是否有分布外能力 |
| P1 | 标量值网络接单步 Bellman 更新 | 真实图/冻结图/重连图/MLP，同生成器与搜索 | 可否突破只覆盖浅层精确标签的限制 |
| P1 | 小型普通网络的逆向动作基线 | 同样训练样本和多档束宽 | 数据便宜的策略路线是否更适合当前资源 |
| P2 | 连接组动作头与普通动作头比较 | 输出定义、训练量、搜索器均相同 | 真实拓扑是否提升动作导航 |
| P2 | 标量距离代理 + 束搜索 | 同模型容量与计算预算 | 廉价标签能否换来更好的实际复原性能 |
| P3 | LHBL 小预算消融 | 独立区分搜索采样和目标更新 | 标签质量是否值得其额外计算 |
| P3 | 高估惩罚/PDB 蒸馏 | 独立精确测试，最优性检查 | 能否在引导强度与高估率间取得可解释权衡 |
| P4 | Q*、GPU 常驻搜索、世界模型 | 先确认瓶颈及新任务需要 | 额外系统复杂度是否有实际收益 |

训练资源先以“累计见到状态数”和“墙钟时间”双重记账。真实图与 MLP 应至少做两组对照：近似参数匹配、近似时间匹配；循环内部更新次数与稀疏操作开销也需记录。这里不预设某一训练规模能在 8 GiB 显存上复现大论文成绩。

### 推荐评估表

| 维度 | 至少记录 |
|---|---|
| 正确性 | 返回路径逐步执行后是否复原、非法动作数 |
| 成功率 | 独立状态数量、成功/超时/扩展耗尽，置信区间 |
| 解质量 | 平均/中位解长；有精确答案时记录最优率和额外步数 |
| 搜索成本 | 生成/扩展节点、网络调用与估值状态数、峰值内存 |
| 延迟 | 包含编码与搜索的墙钟时间，p50/p95 |
| 值函数 | MAE、逐深度误差、排序相关、高估比例与幅度 |
| 策略函数 | 动作交叉熵、贪心复原率、固定束宽的复原率 |
| 训练成本 | 时间、样本数、吞吐、峰值显存、模型参数数 |
| 泛化 | 训练覆盖层与未覆盖层分别统计；多个数据划分/种子 |

教师求解器可提供可行解上界。只有教师在该口径下证明最优，才能称其长度为 d*；普通 Kociemba 两阶段可行解不等于最优标签。[算法作者说明](https://kociemba.org/math/twophase.htm)

## 9. 作者代码与复现入口

| 入口 | 核查状态 | 首先阅读 |
|---|---|---|
| [DeepCubeA](https://github.com/forestagostinelli/DeepCubeA) | 作者 Python 3/PyTorch 版本已核对 README | `ctg_approx`、`updaters`、`search_methods`、版本差异 |
| [EfficientCube](https://github.com/kyo-takano/efficientcube) | 作者仓库，含模型与结果入口 | 魔方 notebook、束搜索、`results` |
| [AlphaCube](https://github.com/kyo-takano/alphacube) | EfficientCube 作者 README 链接的独立包 | HTM 模型及输入/动作约定；本次未独立核对全部实现 |
| [CayleyPy Cube](https://github.com/khoruzhii/cayleypy-cube) | 原 `k1242` 地址重定向到此仓库 | 数据生成、距离代理、束搜索、复现实验配置 |
| [GraphDiffusion](https://github.com/kitft/GraphDiffusion) | 作者论文关联仓库 | 前向探索、逆过程、时间条件模型 |
| [DeepCubeAI](https://github.com/misaghsoltani/DeepCubeAI) | 作者论文关联仓库 | 世界模型、目标条件启发函数、复现说明 |
| [LHBL](https://github.com/SPL-BGU/limited-horizon-bellman-learning) | 作者 AAAI 2026 关联仓库 | 局部搜索与目标生成的分离 |
| [GPUAStar](https://github.com/misaghsoltani/GPUAStar) | 作者 SoCS 2026 关联仓库 | 性能剖析、GPU 队列/去重、硬件条件 |

本次核查了主要页面与材料，没有安装这些包、下载权重或运行仓库。正式复现前还需核对许可证、当前依赖、commit 和模型可用性。尤其不要将社区重实现称为原作者代码。

## 10. 阅读顺序与检索边界

建议顺序：S03 → S05 → S08 → S10 → S11 → S12/S13；需要像素输入时再深入 S06，需要大动作空间时读 S04，需要直接策略时读 S07，需要理解探索分布时读 S09。S01 用作最优搜索背景，S14 保留为需独立审查的最新预印本，S15 用来区分路径规划与机械控制。

已核查的方法主线覆盖价值迭代、策略/价值与 MCTS、自监督动作、距离代理、Q*、世界模型、PPO 奖励塑形、可采纳启发函数和搜索加速。未对所有遗传/进化算法、LLM 求解尝试及本科项目逐一复现；本次未找到足够可核验的一手证据将它们列为当前项目的优先强基线。

部分 OpenReview 页面出现浏览器验证，已使用作者公开 PDF、arXiv 全文及正式会议页面交叉核对。本文保留版本和内部数字差异，避免用搜索引擎的抓取日期代替出版年份。
