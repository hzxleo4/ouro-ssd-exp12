# Ouro · 训练激活与 SSD 卸载

用同一份 Ouro-1.4B 权重研究两个问题。逐项重算可以省下多少激活，代价是多少？如果把所有反向需要的浮点激活移出显存，提前读回能隐藏多少额外时间？

## 在 B200 上运行

首次使用请看 [B200 环境、模型目录和本地 SSD 配置](B200_GUIDE.md)。已有环境沿用原来的 `.env`。从仓库根目录运行，先用较小配置保证常驻基线有机会放下。

```bash
git pull --ff-only
python3 run_b200.py --exp3
```

这条命令会先做一次短测，再做激活拆分、六种重算对照和全量卸载。默认 1024 tokens、单卡 batch 1、4 轮 × 24 层。报告在 [本机 8765 端口](http://127.0.0.1:8765/) 打开，远程运行时转发该端口。

| 目标 | 命令 | 测试写入量 |
|---|---|---:|
| 只看激活、计算图和重算代价 | `python3 run_b200.py --breakdown` | 0 |
| 上述对照 + Exp 3，先短测一次 | `python3 run_b200.py --exp3` | 224 MiB |
| 上述对照 + Exp 3，直接用已有 B200 参考值 | `python3 run_b200.py --exp3 --no-probe` | 0 |
| 原 Exp 1、2，逐层重算和 checkpoint 回放 | `python3 run_b200.py --full` | 224 MiB |
| 原 Exp 1、2，额外真实搬运第一轮 checkpoint | `python3 run_b200.py --full --train-dram` | 224 MiB |

Exp 3 的激活全部走限速 DRAM。短测合计写 224 MiB、读 208 MiB。表中不含模型、结果、日志和文件系统元数据。Exp 3 不接受物理 SSD 大规模回放参数。

## 先看哪些结果

1. **激活组成**。选择重算策略，点击计算图上的节点，查看反向保存的精度、形状、独立存储数和容量。
2. **重算代价**。同一组输入与权重下，比较保存量、GPU 峰值、前向耗时、反向耗时和整步增幅。
3. **全量卸载**。把同步卸载、异步写入加按需读取、不同预取深度放在一起。报告分开给出最快深度和符合开销目标的最浅深度，标出反向首次使用时尚未读完的层。

详细方法见 [激活拆分与 Exp 3](docs/activations.md) 和 [Exp 1、2 的 checkpoint 实验](docs/checkpoints.md)。

## 项目结构

| 路径 | 职责 |
|---|---|
| `run_b200.py` | 选择实验，保留旧版命令 |
| `ouro/` | 模型、设备检查、激活清单和结果归档 |
| `storage/` | 物理盘短测、DRAM 限速、全量激活搬运 |
| `experiments/` | Exp 1、2 的追踪回放，以及新实验的计时、校验和策略比较 |
| `visualize.py`、`reports/` | 从结果目录或 ZIP 生成离线 HTML |
| `docs/`、`tests/` | 详细方法和回归测试 |

根目录的 `ouro_model.py`、`exp1_trace.py`、`exp2_ssd.py` 是兼容入口。模型权重和结果文件放在 Git 之外。

## 复查与测试

```bash
# 打开最近一组结果。也可传入指定目录或 ZIP
python3 visualize.py --serve 8765

# CPU 验证，无需模型下载和物理盘测速
python3 -m unittest -v
python3 run_b200.py --exp3 --toy --no-probe --no-serve
```

CPU 小模型验证数据完整性和调度逻辑。B200 的峰值显存、隐藏率和预取深度需要在目标卡上测量。
