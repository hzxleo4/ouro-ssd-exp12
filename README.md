# Ouro-1.4B 单卡训练的激活生命周期与 SSD 回放

**[B200 完整运行指南](B200_GUIDE.md)** · 从克隆仓库、确认本地 SSD 和检查直接读写，到三次完整复测及 SSH 远程查看报告。

在 Linux 服务器上运行。Exp 1 实际执行完整训练步，Exp 2 实际读写指定文件系统，再用训练时间线估计预取是否赶得上反向计算。两项实验分开执行，训练期间不把激活写盘。Exp 2 的 GPU 等待、节省显存及步时增量均为推算值。

## 一条命令跑完整实验并查看报告

已配置好模型和 SSD 目录后，在服务器的仓库目录执行以下命令。

```bash
python3 run_b200.py --full
```

`--full` 运行 4 个配置，每个配置独立重复 3 次，每次预热 3 步、计时 20 步，压力组 Batch 为 64。完整运行预计写入约 141 GiB。程序保存 HTML 和 ZIP，并启动 [本地报告服务](http://127.0.0.1:8765/)。远程访问时需要转发 8765 端口。批处理作业可追加 `--no-serve`。

已有模型配置时，更新代码、安装依赖后只需执行一次 `python3 run_b200.py --configure-ssd`，按提示输入本地 SSD 的可写目录。此命令只检查并保存目录。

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
- 查看磁盘读写带宽和 P99 延迟，切换真实磁盘请求、平均延迟模拟和 P99 压力情景。点击曲线或表格查看对应的逐层 I/O 时间线。真实请求模式下的 GPU 等待与峰值降幅仍是估算。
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
- 默认快速组临时文件最大 2 GiB，计划向文件系统写约 12.5 GiB。四组单次运行的临时文件最大 6 GiB，累计约 47 GiB。`--full` 三次累计约 141 GiB。数值不含模型下载、日志、SSD 内部写放大。增加重复数或单组请求数会增加写量。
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
# 完整校准、离线估计及按时间线发起真实 I/O
python exp2_ssd.py --trace exp1_main/trace_00/trace.json \
  --out exp2_main

# 只用已有结果重新计算，零 SSD 测试流量
python exp2_ssd.py --trace exp1_main/trace_00/trace.json \
  --reuse-bench exp2_main/calibration.json --offline \
  --leads 0,2,4,8,16,32,64,96 --slots 8 --stage-slots 4 --out exp2_more_slots

# 只测 64 MiB 请求，无需模型或 PyTorch
python exp2_ssd.py --bench-only --block-mib 64 \
  --qds 1,2,4 --requests 128 --out nvme64
```

**校准**　Python 标准库调用 Linux preadv/pwritev 和 O_DIRECT。每个线程最多一个在途请求，QD 表示上限。使用独占新建且立即解除文件名的普通临时文件，关闭描述符时释放空间。激活内容以预填随机数据替代。预写、fdatasync 和回读检查位于计时区外，不清系统缓存，不打开裸设备，不对已有文件写入。直接 I/O 不支持时失败，不自动切到 buffered I/O。容器、网络文件系统、虚拟磁盘或设备缓存仍可能改变测到的路径。

纯读、纯写和读写各半的混合请求均记录服务时间及吞吐。默认 QD 1 和 4。64 MiB 时每项默认 32 个请求，256 MiB 时为 8 个。小样本 P99 常接近最大值，见 low_sample。正式测尾延迟可增加 `--requests` 和 `--reps`。指定更多请求将等比例增加临时空间和写入量。默认没有测长期稳态或 SSD 内部写放大。

**回放**　固定每步选 24 份。first 选第一轮，uniform 在四轮各选第 1、5、9、13、17、21 层，longest 选时间窗口最长的 24 份，last 选末轮。same_as_first 为真表示与首轮选法一致。所有策略按同样的逻辑字节比较，额外引用的块只计流量，不计显存收益。

- `mode=live` 在 CPU 上按时间戳真实发出 QD1 SSD 写和读，抽查读回内容。默认跑首轮按需读、首轮提前两层预取和均匀提前两层预取。可加 `--live-policies first,uniform,longest,last --lead 8 --live-reps 3`。首轮按需读取对照总会保留。
- `mode=mean` 使用 QD1 的实测平均服务时间和主存复制中位数。大于 1 的 QD 只用于评估可用带宽，未代入串行回放。`mode=p99` 为每次请求套用对应 P99 的压力情景，不能当成训练步 P99。
- 按每层前向结束发起 D2H，主存写缓冲用完时源数据继续留在显存。所有写入先于读回。读取按实际反向首次访问顺序，最早从反向开始，提前层数按全部 96 层计。读回缓冲默认限制 2 份，第一次消费后释放一个名额。单独模拟 D2H、SSD、H2D 三条时间线。每次缺页等待都会顺延后面的计算截止时间，避免把同一次延迟重复累计。
- GPU 在回放阶段不参与搬运。模型没有覆盖共享总线竞争、额外分配、碎片、动态调度和真实并发训练。live 中的 SSD 请求用时是真实测量，GPU 就绪时刻来自复制校准，HBM 收益依赖预测。Exp 3 才能给出实际加速和 OOM 改善。
- `--offline` 只关闭真实回放。若不同时指定 `--reuse-bench`，仍会实际运行 SSD 校准。复用时须匹配请求大小。详细采集步明显比基线慢时，可用 `--scale 0.9` 等比例缩短计算时间做敏感性分析，建议按 baseline_median_ms 除以采集步 wall_ms 选取比例，并保留原始结果。

## 第一次看结果

从压缩包的 `baseline.csv` 和 `comparison.csv` 开始。筛选 mode 为 live，比较同一配置下的策略。

| 指标 | 如何读 |
|---|---|
| released_at_peak_MiB | 在原峰值区间内 D2H 已完成且 H2D 尚未开始的独占输入容量 |
| on_ssd_at_peak_MiB | 上述容量中 SSD 写入也已完成的部分 |
| estimated_reduction_MiB | 对每个采样区间扣除全程不在 GPU 的独占块后，重新取最大峰值得到的预计降幅 |
| missed、stall_sum_ms | 预计未赶上反向的请求数、累计新增等待 |
| max_issue_lag_ms | 主机发起真实请求的最大延迟，过高时检查 CPU 干扰 |
| same_as_first | 若最长复用间隔与首轮选出同一批，不据此主张轮次策略优于通用策略 |

原始设备测量在 `bandwidth.csv` 和 `io_samples.csv`。相同请求大小的第二组会复用当轮校准，保留 calibration.json。逐请求回放在 `replay_layers.csv`，按 logical 对齐到 lifetimes.csv。计时单位 ms，容量用二进制 MiB/GiB。若首轮策略有明显容量收益且等待较小，再进入训练过程中真正异步搬运的原型实验。

## 无 GPU 自检

```bash
python -m unittest -v test_exp12
python run_b200.py --toy
```

单元测试使用缩小宽度的 24 层 × 4 轮模型、完整参数维度的 meta 结构检查和可手算的回放样例。toy 命令使用 6 层小模型与小文件，验证整个流程，结果不能代表 B200。Exp 2 可以独立于 PyTorch 运行。

## 版本与来源

- [Ouro-1.4B 固定版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) 与之前的 Ouro 单卡选择性卸载实验保持一致。代码包不含模型权重。
- [NVIDIA GPU 计算能力](https://developer.nvidia.com/cuda/gpus)
- [PyTorch Blackwell 支持](https://pytorch.org/blog/pytorch-2-7/) 与 [官方 wheel 安装版本](https://pytorch.org/get-started/previous-versions/)
