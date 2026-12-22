# FedReSP 实验复现

[English](README.md) · [实验协议](docs/protocol.md) · [上游来源与许可](THIRD_PARTY.md)

本项目研究联邦长尾分类中的全局精度与个性化精度。FedReSP 从第 1 轮学习分类器旋转。第 180 轮结束后固定教师，在第 181 轮开始时执行一次硬重标记。表征分支使用重标记结果，客户端的两个分类头继续使用原始标签。两路蒸馏只保护原标签对应的全局训练样本数大于 100 的样本。

| 模式 | 用途 |
| --- | --- |
| `fedresp` | 完整方法 F |
| `no-kd` | 消融 A，将两路蒸馏权重同时置零 |
| `fedrela` | 原版 FedReLa + FedLoGe 对照，独立训练 200 轮 |

## 先检查配置

从项目根目录执行。前三条命令只打印配置、下载固定版本的上游源码、生成校验后的实验目录，均不训练。上游下载只需要执行一次。

```bash
python -m fedresp plan
python -m fedresp fetch
python -m fedresp prepare
```

离线使用时，可跳过下载并为 `prepare`、`data`、`train` 指定 `--upstream`，指向固定提交的未修改源码。请保留原始换行格式。

## 在远程 Linux 单卡环境运行

按[英文说明](README.md#gpu-server)准备 Python 3.10 和 PyTorch 环境。以下为默认主实验，使用 CIFAR-100-LT、IF 100、α 0.3、Seed 1。最后三条训练命令应顺序运行。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m unittest discover -s tests -v
python -m fedresp data --variant fedresp
python -m fedresp train --variant fedresp
python -m fedresp train --variant no-kd
python -m fedresp train --variant fedrela
```

要改用 CIFAR-10-LT、IF 50、α 10、Seed 1，可在服务器执行以下命令。替换 `--variant` 即可运行相同配置的对照组。

```bash
CUDA_VISIBLE_DEVICES=0 python -m fedresp train --variant fedresp \
  --dataset cifar10 --if 50 --alpha 10 --seed 1
```

## 如何核对实验

- `--if` 传 50 或 100。程序会转换为数据加载器使用的 0.02 或 0.01。
- `--alpha` 支持 0.1、0.3、10，`--seed` 支持 1、2、3。配置可用不代表曾经完成了该组合。
- 同一配置下，F 和 A 共用前 180 轮。日志从 0 计数，`round179.pt` 对应完成第 180 轮，索引 199 对应第 200 轮。
- `python -m fedresp.metrics runs > results.csv` 从已完成的 `FINAL.json` 导出百分数。每个种子独立一行，不用图上插值或未核验表格填补缺失结果。
- 评估 PM 时，上游代码使用客户端测试集的类别计数处理缺失类别。比较结果应注明这一条件。蒸馏样本筛选仅使用原始训练集计数。
- 训练只读取本次复现流程生成的可信断点。请勿把外部权重复制进运行目录。程序拒绝覆盖未完成的运行，需另设 `--out` 保存新实验。

仓库仅分发代码和文档。原始数据、模型权重、运行日志、服务器配置、论文及示意图均未纳入。
