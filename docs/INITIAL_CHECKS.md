# 初始化验证记录

日期：2026-10-12（Asia/Shanghai）。

## 环境

- Python：D:\conda\envs\lerobot\python.exe，3.12.14。
- PyTorch：2.11.0+cu128；NumPy：2.2.6；PyArrow：25.0.1。
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8 GiB；CUDA 可用。
- 未安装包或修改共享环境；启动脚本设置的 PYTHONPATH 在执行结束时恢复。

## 数据

从复原态进行精确 BFS，面转动计步，深度 0～3：
- 状态总数 3502；各深度数量 1 / 18 / 243 / 3240。
- 训练 2801、验证 350、测试 351；按状态隔离。
- 指纹：f448f6b713a9e71b9260e9b2c26b0363d3e87bdb17b3b040fd69883d4e757237。

## 短程训练

在 GPU 上各训练 12 个 epoch，保存验证集最优检查点：

| 模型 | 可训练参数 | 最佳验证 MAE | 测试 MAE | 测试 RMSE |
|---|---:|---:|---:|---:|
| 普通 MLP | 58241 | 0.2383 | 0.2336 | 0.3228 |
| 合成稀疏图 | 6241 | 0.5672 | 0.5631 | 0.6232 |

两种模型均结合搜索复原抽取的 5 个浅层测试状态，预算为每个状态 5000 次扩展、3 秒。该小样本结果仅验证流程；参数量不同，图为合成图，不能据此判断 MaleCNS 拓扑是否优于普通网络。

保存位置：
- runs/smoke-baseline/best.pt、evaluation.json。
- runs/smoke-connectome-demo/best.pt、evaluation.json。
- 每个目录另有 manifest.json、metrics.jsonl、summary.json。

对于 R U F，合成图模型配合搜索得到 F' U' R'，实际执行后完全复原。

## 自动检查

最终检查结果见 runs/initial-checks/tests.txt。检查内容包括转动置换、邻面方向、逆动作、固定中心、已知交换子、浅层最短距离、数据隔离、预算退出、图导入过滤、连接聚合、CPU/CUDA 梯度、连接符号和拓扑、状态活动重置、冻结参数、重连对照及检查点往返。

初始化时真实官方数据尚未下载或训练，导入器以本地官方字段格式的测试文件验证。后续已完成官方下载和真实图多种子实验，见 [真实实验记录](REAL_EXPERIMENTS.md)。
