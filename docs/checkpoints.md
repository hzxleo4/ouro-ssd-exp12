# Exp 1 和 Exp 2 · checkpoint 的生命周期与回放

**[B200 完整运行指南](../B200_GUIDE.md)** · 从克隆仓库、确认本地 SSD 和检查直接读写，到三次完整复测及 SSH 远程查看报告。

在 Linux 服务器上运行。默认先短测一次本地 SSD，再用主存模拟 SSD。Exp 1 实际训练并采集时间线，Exp 2 在 DRAM 中搬运同尺寸数据，估计等待时间及显存收益。加 `--train-dram` 可额外测量训练时真实 checkpoint 的主存传输。

## 一条命令跑完整实验并查看报告

已配置好模型和 SSD 目录后，在服务器的仓库目录执行以下命令。

```bash
python3 run_b200.py --full
```

`--full` 运行 4 个配置，每个配置独立重复 3 次，每次预热 3 步、计时 20 步，压力组 Batch 为 64。整套只在开始时向 SSD 写 224 MiB、读 208 MiB 用于校准，重复运行共享这次校准。程序保存 HTML 和 ZIP，并启动 [本地报告服务](http://127.0.0.1:8765/)。远程访问时需要转发 8765 端口。批处理作业可追加 `--no-serve`。

已配置两个目录时，执行 `git pull --ff-only` 即可。只有模型配置时，安装依赖后执行一次 `python3 run_b200.py --configure-ssd`，按提示输入本地 SSD 的可写目录。此命令只检查并保存目录。

## 控制 SSD 写入量

| 操作 | 命令 | SSD 测试写入量 |
|---|---|---:|
| 短测一次并回放 | `python3 run_b200.py --full` | 224 MiB |
| 同时测真实 checkpoint 在主存的移出与读回 | `python3 run_b200.py --full --train-dram` | 224 MiB |
| 直接用已有 B200 参考值 | `python3 run_b200.py --full --train-dram --no-probe` | 0 |
| 复用一次短测 | `python3 run_b200.py --full --ssd-profile /path/to/ssd_profile.json` | 0 |

每条命令对应一次独立启动。写入量只计算基准测试的数据请求，不含模型下载、结果文件、日志、文件系统元数据或设备内部写放大。两个免校准选项均不需要 `SSD_DIR`。单独运行 `exp2_ssd.py` 时也遵守相同的读写规则。

**短测与限速。** 程序使用 O_DIRECT、QD1、16 MiB 请求和一个 32 MiB 临时文件。预写两块并回读一块，再分别测 8 次纯写、8 次纯读和 8 次读写交替。合计写 14 块、读 13 块。校准结束即关闭文件。之后主存按方向模拟读写，目标时间等于数据量除以对应吞吐。先复制整个块，再等待剩余时间。若主存复制本身比目标更慢，会记录 `copy_overruns`。QD1 回放按先写后读调度，混合吞吐用于对照。

**固定参考。** `--no-probe` 使用读 6.8、写 4.1、混合 5.24 GiB/s 和 P99 39、62、59 ms。按 256 MiB 为参考块的假设，平均读写目标约 36.76 和 60.98 ms。压力模拟按块大小线性缩放 P99，且下限为平均目标。短测只有 8 次请求，每组样本 P99 即最大值。小块外推不能复现持续大块写入、盘内 GC 或稳定尾延迟。需要复现实验时保存 `ssd_profile.json`。

**实际训练对照。** `--train-dram` 在各个带回放的配置中追加一对使用相同输入和权重的前向与反向计算，均不更新参数，不混入原有 20 步统计。保留逐层重算，卸载首轮 24 份输入，反向提前 2 层取回。GPU 版用独立的 D2H 和 H2D 流、两个写缓冲、两个读缓冲和一个串行主存工作线程。传输实际 tensor，SSD 服务时间仍为模拟值。每次检查 loss 和抽样梯度。结果见各组 `train_dram.json` 与报告的训练对照区。单次差值需结合多次独立运行判断。

**内存。** 256 MiB 压力组的回放数据及缓冲合计 6.25 GiB，实际训练对照的存储和四个缓冲合计 7 GiB。两个阶段顺序运行，另需给 PyTorch、权重和系统留空间。程序使用匿名内存，检测到系统启用交换空间时要求锁定数据区。空间不足或锁定失败时会停止，不会切换至 SSD。可降低 Batch，或对已有 trace 用 `--offline --no-probe` 做纯计算模拟。

**高写入量的旧模式**仅在显式指定 `--backend ssd` 时运行。完整三轮约写 141 GiB。旧模式的 `--requests`、自定义 `--qds`、`--block-mib` 和 `--reps` 不用于默认短测。

## 首次准备

准备 Python 3.10–3.12 和支持目标 GPU 的 PyTorch。B200 的计算能力为 10.0。已有可用环境时，安装仓库依赖即可。直接使用 PyTorch 内置 SDPA，无需编译 flash-attn 或安装 fio。

```bash
git clone git@github.com:hzxleo4/ouro-ssd-exp12.git Ouro_SSD_Exp12
cd Ouro_SSD_Exp12
python -m pip install -r requirements.txt

# 首次设置模型目录。再次运行实验时可跳过这一行。
python ouro_model.py --configure --download
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"

# 确认本地 SSD 挂载情况，然后输入实际的可写目录
lsblk -o NAME,TYPE,SIZE,ROTA,TRAN,FSTYPE,MOUNTPOINTS
python run_b200.py --configure-ssd

# 可选，先验证前两组配置
python run_b200.py --quick
```

## 模型目录和 SSD 测试目录

在服务器上运行一次 `python ouro_model.py --configure --download`。按提示输入直接存放 `config.json` 和 `model.safetensors` 的目录，例如 `/data/models/Ouro-1.4B`。程序在仓库根目录创建或更新 `.env`，保留其他配置。已有两个文件时直接复用，只有缺失的文件会从固定版本下载，完整下载约 2.87 GB。更改目录不会搬移旧权重。

执行 `python run_b200.py --configure-ssd`，输入已存在的 SSD 目录。程序用 2 MiB 临时文件验证直接读写，成功后只更新 `SSD_DIR`，原有的模型配置不变。需要更换磁盘时再执行一次即可。完整实验启动前也会检查可用空间和直接读写能力。

也可以参考 [.env.example](.env.example) 手动编辑仓库根目录的 `.env`。

```dotenv
OURO_MODEL_DIR=/data/models/Ouro-1.4B
SSD_DIR=/mnt/nvme0/alice
```

```bash
python ouro_model.py                # 只查看当前路径
python ouro_model.py --configure    # 只更新目录
python ouro_model.py --download     # 从 .env 读取路径，补齐缺失文件
```

- 预下载、`run_b200.py` 启动的每组实验和独立的 `exp1_trace.py` 共用这份配置。支持绝对路径、`~/` 和相对于仓库根目录的路径。无需执行 `source .env`。实际的 `.env` 已被 Git 忽略。
- 离线服务器可以先把两个文件复制到配置好的目录。临时传入 `--model-dir /path/to/Ouro-1.4B` 会优先使用该目录并禁止下载，不会更改 `.env`。训练加载时仍会检查配置和权重。
- 没有 `.env` 时沿用启动目录下的 `./Ouro-1.4B/`。如果已有 `.env` 但缺少 `OURO_MODEL_DIR` 或内容为空，程序会提示修正，避免下载到错误位置。
- 整套实验和单独执行的 Exp 2 都从 `.env` 读取 `SSD_DIR`，允许用 `--ssd-dir /实际目录` 临时覆盖。路径为空或不存在时会停止。纯离线回放（`--offline --reuse-bench`）无需 SSD 目录。Exp 2 不加载模型。

## 可选的独立环境

如需单独建环境，下面给出一个支持 Blackwell 的 PyTorch 安装示例。先确认服务器所用驱动与 CUDA 运行时兼容。已有可用驱动和 PyTorch 的容器可以直接使用。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

完成后查看当前目录的 `ouro_results_...zip`。压缩包只包含实验输出、环境信息和日志，不含权重或训练张量。日志包含主机名、设备和本地路径。分享前可先检查。输出目录若已存在会停止，避免覆盖之前的结果。

## 一键查看报告

执行 `run_b200.py` 后，结果目录自动生成 **report.html**，同一份报告也在结果 ZIP 中。只需浏览器，不依赖图表服务或额外 Python 包。使用 `--full` 或 `--serve` 会启动报告服务，`--no-serve` 可关闭它。

如果从自己的电脑通过 SSH 连到 B200，建议登录时直接转发端口。把用户名和主机名换成实际值。

```bash
# 本机执行
ssh -L 8765:127.0.0.1:8765 user@server

# 以下在服务器的仓库目录执行
python3 run_b200.py --full
```

看到终端显示 Report at 后，在本机打开 **http://127.0.0.1:8765/**。若只想验证前两组并查看报告，可改用 `python3 run_b200.py --quick --serve`。查看结束按 Ctrl+C 停止网页服务，已经保存的报告和 ZIP 不受影响。服务只绑定服务器的回环地址，仅提供这份 HTML。使用 VS Code Remote 时也可直接转发 8765 端口。批处理任务建议用 `--full --no-serve`，让作业自动退出。

已跑过的结果不用重新训练，也不会重新测试 SSD。下列命令任选一条，均只需要 Python 标准库。

```bash
# 自动读取当前目录下最近的 ouro_results_*，生成并展示
python visualize.py --serve 8765

# 指定原有结果文件夹或 ZIP
python visualize.py /path/to/results --serve 8765
python visualize.py /path/to/results.zip -o report.html
```

- 顶部切换配置和重复次数。概览按成功运行取中位数，OOM 状态单列。不完整的结果尽量保留。
- 点击复用热力图查看层输入大小、前向结束时间、首次反向访问和 storage 释放观察区间。显存折线来自详细采集步，顶部基线峰值来自关闭采集的计时步。
- 查看短测或参考数据，切换 DRAM 限速回放、平均延迟模拟和 P99 压力情景。点击曲线或表格查看对应的逐层 I/O 时间线。真实请求模式下的 GPU 等待与峰值降幅仍是估算。
- 图表可以单独保存为 PNG，页面支持打印为 PDF。单独使用 `exp1_trace.py` 或 `exp2_ssd.py` 时，可把对应输出目录交给 `visualize.py`。

## B200 建议顺序

| 场景 | Sequence × 单卡 Batch | 每层输入 | 用途 |
|---|---|---|---|
| 校验 | 1,024 × 4 | 16 MiB | loss、梯度、采集开销和两种投影实现，仅 Exp 1 |
| 主实验 | 1,024 × 16 | 64 MiB | 复现旧配置，首轮每方向 1.50 GiB |
| 等 token 对照 | 16,384 × 1 | 64 MiB | 同样 16,384 个 token，观察计算窗口变化 |
| 压力测试 | 1,024 × 64 | 256 MiB | 首轮每方向 6 GiB，测试 SSD 读写是否积压 |

四轮共享 24 层。B200 上无需先制造 OOM，主实验首先测 96 份输入的时间窗口。额外的大批量只用于压力测试，不假定它就是这张卡的容量边界。

```bash
# 常规单次，依次运行四个配置并保存文件
python run_b200.py

# 正式复测并在 8765 端口提供报告
python run_b200.py --full

# 本次临时更换磁盘，跳过压力组
python run_b200.py --ssd-dir /mnt/nvme0 --stress-batch 0
```

- `--quick` 只跑前两组。默认每组预热 3 步，另测 5 个纯训练步和 1 个详细采集步。重放只使用详细步。
- 默认 `--quick` 和 `--full` 各自启动时只短测一次。增加 `--runs` 不增加本次校准写入量。
- 每个配置独立进程。显存不足会写入 `status.json` 和 `baseline.csv`，跳过缺失的回放。校验组失败或其他错误会停止并打包已有结果。禁止把其他 GPU 的峰值当成本机峰值。
- 默认强制 BF16 Flash SDPA 并先运行前反向探针。如果构建不支持，优先检查 GPU 和 PyTorch 环境。可单独用 `--attention auto` 作为另一组，让 PyTorch 选后端，注意峰值和步时可能变化。不要混合汇总。
- 在目标磁盘空闲时测量，尽量固定 GPU 与 CPU/NUMA 绑定。用 `nvidia-smi topo -m`、`lsblk` 和 `findmnt` 核对拓扑与挂载。建议先检查容器是否真的挂入 NVMe 目录。

## Exp 1 单独运行

```bash
CUDA_VISIBLE_DEVICES=0 python exp1_trace.py --batch 16 --seq 1024 --loops 4 \
  --warmup 3 --steps 20 --traces 3 --check --out exp1_main
```

1. 对齐已有 Ouro 实验，使用固定随机 token 和同一版本权重。BF16 模型、非重入逐层重算、FP32 master 与 fused AdamW 状态均在 GPU。整步包含 loss、反向、梯度转换、优化器更新和 FP32 权重回写。每个配置从同一初始权重开始，每步正常更新。
2. `--check` 在不更新权重时比较有无采集的 loss 和每 4096 个元素抽样的梯度。绝对 loss 差大于 1e-4 或相对梯度 L2 大于 0.05 会中止。默认 `--head original` 先做四次投影再混合。加 `--compare-heads` 会另测合并投影误差并写入 numeric.json，不自动替换。可独立运行 `--head merged`。BF16 舍入可能造成差异。
3. 用 saved_tensors_hooks 识别真正保存的 checkpoint 层输入和反向首次解包。用底层 storage 弱引用检测释放并排除额外引用。共享的 RoPE 表和参数不计入这 96 份。门控和输出投影仍可能持有轮次边界输入，所以逻辑搬运量不等于可释放量。每个 checkpoint 预期一份连续输入和一次解包，遇到不匹配直接报错。
4. CUDA Event 在同一计算流上打点，逐层不调用 synchronize。记录张量就绪、层前向结束、反向解包、storage 消失的观察区间。层前向结束作为最后一次前向使用的保守边界。storage 消失反映 PyTorch 引用生命周期，显存池可能仍保留相应块。分段重置峰值统计以定位峰值区间，时间戳不代表精确的显存释放指令。
5. 单独测相同块大小的页锁定主存与 GPU 双向复制，各预热 3 次、采样 32 次。此值不含 SSD，也不代表训练并发时的 PCIe 带宽。

| 文件 | 重点 |
|---|---|
| steps.csv | warmup、baseline、trace 分开，比较 wall_ms、peak_B 和 peak_reserved_B |
| numeric.json | 仅数值检查组输出 |
| host_link.csv、link.json | D2H/H2D 原始数据、每方向中位数及 P99 |
| trace_00/lifetimes.csv | 每层 reuse_ms、first_unpack_ms、storage_free_lo_ms / hi_ms、exclusive |
| trace_00/memory.csv | 相邻事件之间的峰值及区间端点，单位为字节 |
| trace_00/loops.csv | 分轮的复用窗口和排除共享引用后的容量 |
| trace_00/trace.json | Exp 2 输入，含硬件、轨迹和校准数据 |

## Exp 2 单独运行

```bash
# 使用已有训练时间线，短测一次，DRAM 限速回放
python exp2_ssd.py --trace exp1_main/trace_00/trace.json --out exp2_main

# 复用刚才的短测，提前 8 层预取
python exp2_ssd.py --trace exp1_main/trace_00/trace.json --ssd-profile exp2_main/ssd_profile.json --lead 8 --out exp2_lead8

# 只用已有结果重新计算，不产生 SSD 测试请求或分配整组 DRAM
python exp2_ssd.py --trace exp1_main/trace_00/trace.json --reuse-bench exp2_main/calibration.json --offline --leads 0,2,4,8,16,32,64,96 --slots 8 --out exp2_offline

# 只做小规模短测
python exp2_ssd.py --bench-only --out probe
```

**回放**　固定每步选 24 份。first 选第一轮，uniform 在四轮各选第 1、5、9、13、17、21 层，longest 选时间窗口最长的 24 份，last 选末轮。same_as_first 为真表示与首轮选法一致。所有策略按同样的逻辑字节比较，额外引用的块只计流量，不计显存收益。

- `mode=dram` 使用限速主存。默认跑首轮按需读、首轮提前两层预取和均匀提前两层预取。可加 `--live-policies first,uniform,longest,last --lead 8 --live-reps 3`。首轮按需读取对照总会保留。
- `mode=live` 是显式启用旧模式时的真实磁盘回放。`mode=mean` 和 `mode=p99` 都只计算时间线，后者用于压力分析，不能当成实际训练步 P99。
- 按每层前向结束发起 D2H，主存写缓冲用完时源数据继续留在显存。所有写入先于读回。读取按实际反向首次访问顺序，最早从反向开始，提前层数按全部 96 层计。读回缓冲默认限制 2 份，第一次消费后释放一个名额。单独模拟 D2H、SSD、H2D 三条时间线。每次缺页等待都会顺延后面的计算截止时间，避免把同一次延迟重复累计。
- GPU 在 Exp 2 回放阶段不参与搬运。`--offline` 只关闭物理回放，仍需用 `--no-probe` 或已有校准文件才能跳过短测。若采集步明显更慢，可用 `--scale 0.9` 做敏感性分析。

## 第一次看结果

从压缩包的 `baseline.csv` 和 `comparison.csv` 开始。默认筛选 mode 为 dram，比较同一配置下的策略。

| 指标 | 如何读 |
|---|---|
| released_at_peak_MiB | 在原峰值区间内 D2H 已完成且 H2D 尚未开始的独占输入容量 |
| on_ssd_at_peak_MiB | 上述容量中存储写入已完成的部分，DRAM 模式为模拟值 |
| estimated_reduction_MiB | 对每个采样区间扣除全程不在 GPU 的独占块后，重新取最大峰值得到的预计降幅 |
| missed、stall_sum_ms | 预计未赶上反向的请求数、累计新增等待 |
| max_issue_lag_ms | 主机发起真实请求的最大延迟，过高时检查 CPU 干扰 |
| same_as_first | 若最长复用间隔与首轮选出同一批，不据此主张轮次策略优于通用策略 |

在结果根目录查看 `io_budget.json`、`ssd_profile.json`。短测的逐请求数据在 `probe_samples.csv`，吞吐汇总在 `probe_bandwidth.csv`。各 Exp 2 目录的 `replay_layers.csv` 包含逐请求时序。实际训练对照的 `train_dram.json` 在对应 Exp 1 目录中。

## 无 GPU 自检

```bash
python -m unittest -v tests.test_exp12
python run_b200.py --toy --train-dram --no-probe
```

单元测试使用缩小宽度的 24 层 × 4 轮模型、完整参数维度的 meta 结构检查和可手算的回放样例。toy 命令使用 6 层小模型与小文件，验证整个流程，结果不能代表 B200。Exp 2 可以独立于 PyTorch 运行。

## 版本与来源

- [Ouro-1.4B 固定版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) 与之前的 Ouro 单卡选择性卸载实验保持一致。代码包不含模型权重。
- [NVIDIA GPU 计算能力](https://developer.nvidia.com/cuda/gpus)
- [PyTorch Blackwell 支持](https://pytorch.org/blog/pytorch-2-7/) 与 [官方 wheel 安装版本](https://pytorch.org/get-started/previous-versions/)
