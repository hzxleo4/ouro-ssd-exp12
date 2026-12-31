# 在 B200 上跑完 Ouro 实验并查看报告

适用于 Linux、Bash 和单张 NVIDIA B200。模型目录和 SSD 测试目录保存在仓库根目录的 `.env`。换终端后，进入仓库并激活原来的 Python 环境即可，无需再次输入路径。

## 两个独立实验

两项都在 `main`。已配置模型和 SSD 目录时，先在原仓库更新一次。

```bash
cd ~/ouro-ssd-exp12
git switch main
git pull --ff-only
```

**激活拆分与重算代价**只跑六组常驻策略，不测速。点击报告中的计算图节点，查看实际保存的张量和重算代价。

```bash
python3 run_b200.py --breakdown
```

**Exp 3 全量激活卸载**可直接启动。一次短测后，把激活移入限速主存，比较常驻、同步、异步按需和不同预取深度。

```bash
python3 run_b200.py --exp3
```

- 两个命令相互独立，各自默认从 1K、batch 1、4 轮开始。结果分别保存到 `ouro_results_breakdown_*` 和 `ouro_results_exp3_*`。
- Exp 3 默认测提前 1、2、4、8、16 和 24 个逻辑层。用 `--leads 1,2,3,4` 可缩小范围。使用 `--no-probe` 可以直接复用固定 B200 参考值。
- 先查看不重算基线是否放得下，再将 `--batch` 调到 2 或 4。完整激活需要的主存和显存都比 checkpoint 实验多。
- 转发服务器 8765 端口打开[报告](http://127.0.0.1:8765/)。默认服务会保持运行。若想连续运行两项，给第一条命令加 `--no-serve`，之后可直接打开各自目录中的 `report.html`。

另见[指标口径和结果文件](docs/activations.md)。

## Exp 3 可选对照 · Batch 与跨批流水

已有模型和 `.env` 时在仓库根目录执行下面这一条。普通 Exp 3 的预取扫描可单独运行。

```bash
python3 run_b200.py --exp3 --pipeline
```

- 每组 8 条样本，序列 1024，4 轮。默认每项计时 1 组，不做额外预热。计时包含填充和排空。
- 每次前向处理 1、2、4 条样本。每种大小分别测常驻、同步、异步 W1、流水 W2。W 是同时在途的微批数，两种异步策略都提前 2 个逻辑层预取。
- 一次命令只短测一次 SSD，写 224 MiB、读 208 MiB。激活在限速主存中搬运。用 `--no-probe` 跳过短测，或加 `--ssd-profile 上次结果目录/ssd_profile.json` 保持带宽完全一致。后两种选项互斥。
- 转发 8765 后打开 [交互报告](http://127.0.0.1:8765/)，或打开 `ouro_results_exp3_pipeline_*/report.html`。报告可切换到任意测量项的时间线。

**缩小复测范围。** 如果初测中 B2 较快，固定 B2，增加微批数量，比较窗口 1、2、4。下面的命令复用参考带宽。若首轮使用了短测，比较两次数据时应把 `--no-probe` 换成上一条所述的 `--ssd-profile`。

```bash
python3 run_b200.py --exp3 --pipeline --batch 2 --global-batch 16 \
  --windows 1,2,4 --lead 2 --warmup 1 --steps 3 --no-probe
```

**显存和主存。** 默认 B4、W2 时一组只有两个微批，主要测到填充和排空。需要稳态样本时可用 `--global-batch 16` 或 32。每多保留一个在途微批，就多一份完整激活和暂存缓冲。用 `--max-host-gib 96` 可将单项卸载缓冲限制为 96 GiB，系统及其他进程的占用另计。预算不足会跳过该项，不会改用 SSD 存放激活。

**读结果。** 在 `batch_summary.csv` 先看 `pipeline_gain_pct`，正数代表流水比相同 B 的单微批异步吞吐更高。再看 `io_floor_x`，大于 1 说明即使完全隐藏计算也达不到常驻速度。若 `target_ms` 已接近 `wall_ms`，继续加深流水的空间很小。

## 原有 Exp 1 和 Exp 2

**已有两个目录配置时**只需在仓库目录执行 `git pull --ff-only`。已有 `.env` 会继续生效。仅配置过模型目录时，先更新并按提示输入 SSD 目录。

```bash
git pull --ff-only
python3 -m pip install -r requirements.txt
python3 run_b200.py --configure-ssd
```

**以后每次运行**只需这一条命令。报告服务启动后，通过 SSH 或 VS Code 转发的 8765 端口打开 [可视化报告](http://127.0.0.1:8765/)。

```bash
python3 run_b200.py --full
```

**完整实验**包含 4 个配置，每个配置独立运行 3 次。每次预热 3 步、正式计时 20 步，另采集 1 步详细时间线。默认全套只在开始时做一次 SSD 短测，写 224 MiB、读 208 MiB。之后所有回放使用 DRAM。文件系统元数据、结果文件、日志与模型下载另计。

### 选择实验方式

```bash
# 建议用这条做后续实验。短测一次，额外验证真实 checkpoint 在 GPU 和主存之间的传输
python3 run_b200.py --full --train-dram

# 已有本机测速结果，跳过所有 SSD 基准读写
python3 run_b200.py --full --train-dram --no-probe

# 也可复用之前保存的短测数据
python3 run_b200.py --full --train-dram --ssd-profile /path/to/ssd_profile.json
```

每次选一条即可。默认使用 16 MiB 块、QD1，按实测读写带宽限速。混合读写单独列出。短测每组仅 8 个请求，P99 用于压力模拟。`--no-probe` 使用已有参考值，读、写、混合分别为 6.8、4.1、5.24 GiB/s，P99 为 39、62、59 ms，假定参考块为 256 MiB。不要将不同块大小外推的尾延迟视为重新实测。

`--train-dram` 保留重算，额外对比同一输入和权重下的两次前向及反向，不执行参数更新。第 1 轮的 24 个层输入真实搬到主存，提前 2 层预取。结果见报告的训练对照区及 `train_dram.json`。Exp 2 仍用等量数据回放。只有显式选择 `--backend ssd` 才进行旧版大规模磁盘测试，完整三轮约写入 141 GiB。

## 1. 在本机登录并转发端口

将 `user@server` 换成 B200 所在机器的 SSH 登录地址。

```bash
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 user@server
```

如果已经配置好目录、仓库位于 `~/ouro-ssd-exp12` 且使用仓库里的 `.venv`，也可以每次从本机执行下面这一条命令，同时建立端口转发并运行完整实验。按实际情况替换用户名、服务器和 Python 路径。已通过上面的命令登录时，直接在服务器运行 `python3 run_b200.py --full` 即可。

```bash
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 user@server 'cd ~/ouro-ssd-exp12 && .venv/bin/python run_b200.py --full'
```

使用 VS Code Remote SSH 时，可直接在远程终端执行下面的步骤。报告生成后，在 **Ports → Forward a Port** 输入 `8765`。如果集群的登录节点与计算节点分开，端口转发的目标应是实际运行报告服务的计算节点。

## 2. 在服务器上下载或更新代码

首次下载使用 HTTPS，默认目录为 `~/ouro-ssd-exp12`。

```bash
cd "$HOME"
git clone https://github.com/hzxleo4/ouro-ssd-exp12.git
cd ouro-ssd-exp12
```

已下载时跳过上面的克隆命令，在已有仓库目录执行以下命令。若之前按 README 把目录命名为 `Ouro_SSD_Exp12`，请改用自己的实际路径。

```bash
cd ~/ouro-ssd-exp12
git pull --ff-only
```

## 3. 找出目标本地 SSD

先看 GPU 和磁盘。重点找 NVMe 设备下面实际挂载的分区或逻辑卷。

```bash
nvidia-smi
lsblk -e 7 -o NAME,TYPE,SIZE,ROTA,TRAN,FSTYPE,MOUNTPOINTS,MODEL
df -hT -x tmpfs -x devtmpfs
```

例如，下表中可优先检查 `/data` 和 `/mnt/ssd`。实际机器的路径可能不同。

```text
NAME         TYPE  SIZE ROTA TRAN FSTYPE MOUNTPOINTS
nvme0n1      disk  1.9T    0 nvme
└─nvme0n1p1  part  1.9T    0      ext4   /
nvme1n1      disk  7.6T    0 nvme
└─nvme1n1p1  part  7.6T    0      xfs    /data
nvme2n1      disk  7.6T    0 nvme
└─nvme2n1p1  part  7.6T    0      xfs    /mnt/ssd
```

| 字段 | 怎么看 |
| --- | --- |
| NAME、TYPE | 顺着物理盘、分区、RAID 或 LVM 的层级找到实际文件系统 |
| ROTA、TRAN | `0` 表示非旋转设备，`nvme` 表示 NVMe 传输类型。两项都不能单独证明是本地独占盘 |
| FSTYPE | 常见本地文件系统有 ext4、XFS。避开 tmpfs、NFS、Ceph、Lustre 和容器的 overlay 层 |
| MOUNTPOINTS | 传给程序的是挂载点下可写的目录，例如 `/data/alice`。不要传 `/dev/nvme1n1` |

可用下面两条命令核对候选目录。把 `/data/alice` 换成自己的目录。第 5 步会把最终选择写进 `.env`。

```bash
findmnt -T /data/alice -o SOURCE,TARGET,FSTYPE
df -hT /data/alice
```

检查 `SOURCE` 和 `TARGET` 是否与所选数据盘一致。例如 `/data/alice` 对应 `/dev/nvme1n1p1` 挂在 `/data`。若预期的数据盘落到了系统根目录 `/`，先核实是否挂载成功。容器里看不到底层盘时，依据集群分配的本地 NVMe 挂载信息确认后再测试。尽量选择没有其他作业同时使用的数据盘。

## 4. 准备 Python 和 PyTorch

使用 Python 3.10–3.12。若当前环境已经能在 B200 上运行 PyTorch，安装仓库依赖即可。

```bash
python3 -m pip install -r requirements.txt
```

若需要新环境，可使用下面的 PyTorch 2.8.0 + CUDA 12.8 示例。服务器驱动需支持对应的 CUDA 运行时。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r requirements.txt
```

以下命令保留调度器已设置的 GPU 可见范围，未设置时默认选择 0 号卡。程序使用第一个可见设备。独占服务器上若要改用其他空闲卡，可在此之前指定 `export CUDA_VISIBLE_DEVICES=1`。

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
python3 - <<'PY'
import torch
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("当前 Python 环境无法使用 CUDA")
print("GPU", torch.cuda.get_device_name(0))
print("BF16", torch.cuda.is_bf16_supported())
print("Arch", torch.cuda.get_arch_list())
PY
```

### 设置 Ouro 模型目录

在仓库根目录执行一次以下命令。按提示输入模型目录的绝对路径，例如 `/data/models/Ouro-1.4B`。请填写直接存放 `config.json` 和 `model.safetensors` 的那个目录。已有模型时，直接指向现有文件夹即可。

```bash
python3 ouro_model.py --configure --download
```

程序将路径写入仓库根目录 `.env` 的 `OURO_MODEL_DIR`，再检查两个文件。缺失时只补下载缺失项，首次完整下载约 2.87 GB。更改路径不会自动移动旧模型。`.env` 不随 Git 提交。如需手动设置，可参考 [.env.example](.env.example)。

已经设置过模型路径时，可以跳过这次配置。整套实验和独立运行的 Exp 1 都会读取同一份 `.env`。Exp 2 不加载模型，磁盘测试使用第 5 步设置的 `SSD_DIR`。

```bash
# 只查看当前配置的模型目录
python3 ouro_model.py
```

只更新路径可用 `python3 ouro_model.py --configure`。离线运行时，预先把两个文件放入该目录。若临时追加 `--model-dir /实际模型目录`，这次实验会优先使用指定目录，缺失文件时直接报错。没有 `.env` 时仍默认使用启动目录下的 `./Ouro-1.4B/`。

## 5. 保存 SSD 目录并验证直接读写

在服务器上运行以下命令，按提示输入第 3 步确认过的、已存在的可写目录。不要输入裸设备名。

```bash
python3 run_b200.py --configure-ssd
```

程序显示实际目录、挂载信息和可用空间，用 2 MiB 临时文件测试 O_DIRECT 写入与回读。检查成功后，程序将绝对路径写入 `.env` 的 `SSD_DIR`，保留原有模型路径和其他设置，然后退出。检查失败时原配置保持不变。直接读写测试无法确认底层一定是本地 NVMe，仍需核对第 3 步的挂载信息。

配置完成后，`.env` 中的两项可能如下。模型目录用于长期保留权重，SSD 目录用于实验临时文件，结果仍写入启动目录。

```dotenv
OURO_MODEL_DIR=/data/models/Ouro-1.4B
SSD_DIR=/mnt/nvme0/alice
```

更换磁盘时可以重新执行配置命令。要临时更换一次测试目录，给实验命令追加 `--ssd-dir /实际目录`，这不会改写 `.env`。默认短测要求配置已有 SSD 目录。使用 `--no-probe` 或 `--ssd-profile` 时可跳过第 3、5 步。

## 6. 跑完整实验并启动报告服务

```bash
python3 run_b200.py --full
```

短测临时文件只占 32 MiB，另外检查 256 MiB 余量。压力组的回放数据及缓冲需要 6.25 GiB 主存，选择真实 checkpoint 对照时该阶段需要 7 GiB 主存，另需预留模型和系统内存。发现系统开启 swap 时要求锁定数据区，无法锁定或主存不足时停止，不回退到大规模写盘。每个配置跑 3 次，每次预热 3 步、计时 20 步。结束后生成 HTML 和 ZIP，并在服务器的 `127.0.0.1:8765` 提供报告。要更换端口可用 `--full --serve 8766`，同时调整本机端口转发。

| 序列长度 | 单卡 Batch | Loop | 实验内容 |
| ---: | ---: | ---: | --- |
| 1,024 | 4 | 4 | Exp 1，检查 loss、梯度和采集开销 |
| 1,024 | 16 | 4 | Exp 1 + Exp 2，主实验 |
| 16,384 | 1 | 4 | Exp 1 + Exp 2，等 token 长序列对照 |
| 1,024 | 64 | 4 | Exp 1 + Exp 2，显存和 I/O 压力测试 |

Exp 1 执行完整训练步并采集 96 个逻辑层的激活时间线。Exp 2 在主存中按时间线回放，GPU 等待和显存降幅均为估计。查看 `io_budget.json` 核对整套校准读写量，查看 `comparison.csv` 中的 `mode=dram` 比较不同策略。某组显存不足时，先检查 `baseline.csv` 和对应目录的 `status.json`。

## 7. 在本机打开报告

等终端出现 `Report at http://127.0.0.1:8765/`，保持 SSH 会话运行，在自己电脑上打开 **[http://127.0.0.1:8765/](http://127.0.0.1:8765/)**。若 VS Code 映射到其他本地端口，请使用 Ports 面板显示的本地地址。

- 选择实验配置和独立运行次数，查看显存峰值、层输入复用热力图、SSD 带宽和 P99 延迟。
- 点击策略或曲线上的点，查看逐层读写与反向使用时间。单图可导出 PNG，整页可打印成 PDF。
- 查看结束按 Ctrl+C 停止服务。结果目录 `ouro_results_时间戳/` 中的 `report.html` 和同名 ZIP 均保留在启动命令的工作目录。共享 ZIP 前可先检查日志中的主机名和路径。

## 8. 重新查看已有结果

重新建立第 1 步的端口转发后，在仓库目录执行。默认读取最近一次结果，不重跑训练和 SSD 测试。

```bash
python3 visualize.py --serve 8765
```

也可以指定一个已有的结果目录或压缩包。

```bash
python3 visualize.py /path/to/your_results.zip --serve 8765
```

批处理作业可使用 `python3 run_b200.py --full --no-serve`，保存 HTML 和 ZIP 后自动退出。随后在能读取结果的机器上运行本节命令。
