# Ouro · 训练激活与 SSD 卸载

用同一份 Ouro-1.4B 权重研究两个问题。逐项重算可以省下多少激活，代价是多少？如果把所有反向需要的浮点激活移出显存，提前读回能隐藏多少额外时间？

## 在 B200 上独立运行两个实验

两项实验都在 `main`，各自从模型权重开始，独立生成 HTML、CSV 和 ZIP。首次配置请看 [B200 指南](B200_GUIDE.md)。已有环境继续使用原来的 `.env`，从仓库根目录执行 `git pull --ff-only`。

| 实验 | 独立命令 | 观察指标 |
|---|---|---|
| 激活拆分与重算 | `python3 run_b200.py --breakdown` | 交互计算图、激活组成、六种策略的显存和时间变化 |
| Exp 3 全量激活卸载 | `python3 run_b200.py --exp3` | 常驻与同步基线、异步按需读取、预取隐藏率、最佳和最浅达标深度 |

任一条都可直接执行。默认 1024 tokens、单卡 batch 1、4 轮 × 24 层。远程运行时转发 8765 端口，打开[可视化报告](http://127.0.0.1:8765/)。

- **激活拆分**无需 SSD 目录。报告保存在 `ouro_results_breakdown_*/report.html`。
- **Exp 3** 只测全量卸载及必要基线，关闭计时阶段的重算。每次短测写 224 MiB、读 208 MiB，所有激活只写限速 DRAM。加 `--no-probe` 使用固定 B200 参考值，跳过物理盘测速。报告保存在 `ouro_results_exp3_*/report.html`。

需要在同一张卡上依次跑完两项时，可以直接复制以下命令。各自生成报告后自动退出，避免端口冲突。

```bash
python3 run_b200.py --breakdown --no-serve && python3 run_b200.py --exp3 --no-serve
```

详见[实验设置、指标和结果文件](docs/activations.md)。旧版 Exp 1、2 仍可通过 `python3 run_b200.py --full` 运行，另见 [checkpoint 实验](docs/checkpoints.md)。

## 在 Exp 3 中比较 Batch 与跨批流水

```bash
python3 run_b200.py --exp3 --pipeline
```

默认将相同 8 条样本切成 8 × 1、4 × 2、2 × 4。每种切法都测常驻、同步卸载、单微批异步和双微批流水。两种异步方式都提前 2 层读回，所有微批共用一个限速 SSD 队列。整轮只短测一次，可加 `--no-probe` 跳过。结果保存在 `ouro_results_exp3_pipeline_*/report.html`。

看报告时先比较同一 B 下的**流水收益**，再看不同 B 的 tokens/s 和主存缓冲。默认每项只测 1 组，复测用 `--warmup 1 --steps 3`。详见 [B200 运行指南](B200_GUIDE.md) 和 [计时口径](docs/activations.md)。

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
