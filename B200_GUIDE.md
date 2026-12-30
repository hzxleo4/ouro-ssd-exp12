# 在 B200 上跑完 Ouro 实验并查看报告

本指南适用于 Linux、Bash 和单张 NVIDIA B200。按顺序执行，只有第一步和最后打开浏览器在自己电脑上完成。服务器终端中请保持同一会话，以便复用 Python 环境和 `SSD_DIR`。

**完整实验**包含 4 个配置，每个配置独立运行 3 次。每次预热 3 步、正式计时 20 步，另采集 1 步详细时间线。默认压力组的临时文件最大约 6 GiB，建议目标盘预留 10 GiB。全部配置成功时，三次合计向文件系统写入约 141 GiB，不含模型下载及日志。

## 1. 在本机登录并转发端口

将 `user@server` 换成 B200 所在机器的 SSH 登录地址。

```bash
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 user@server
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

输入已存在的候选目录。可以输入分配给你的个人目录，无需对整个挂载点有写权限。

```bash
read -r -p "本地 SSD 上可写目录的绝对路径: " SSD_DIR
export SSD_DIR
findmnt -T "$SSD_DIR" -o SOURCE,TARGET,FSTYPE
df -hT "$SSD_DIR"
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

后续直接跑第 6 步即可。整套实验和独立运行的 Exp 1 都会读取同一份 `.env`，无需导出变量或传模型路径。Exp 2 不加载模型，磁盘测试继续使用第 3 步选定的 `SSD_DIR`。

```bash
# 只查看当前配置的模型目录
python3 ouro_model.py
```

只更新路径可用 `python3 ouro_model.py --configure`。离线运行时，预先把两个文件放入该目录。若临时追加 `--model-dir /实际模型目录`，这次实验会优先使用指定目录，缺失文件时直接报错。没有 `.env` 时仍默认使用启动目录下的 `./Ouro-1.4B/`。

## 5. 先验证目录与直接读写

下面的检查使用仓库自己的 I/O 模块。它会在指定目录临时写入 2 MiB，读回校验后释放空间。若出现报错，请先解决目录权限、可用空间或直接 I/O 支持问题。

```bash
python3 - "${SSD_DIR:?请先按第 3 步选择 SSD 目录}" <<'PY'
import shutil
import sys
from pathlib import Path
from direct_io import Scratch, buffer, filesystem

folder = Path(sys.argv[1])
if not folder.is_absolute() or not folder.is_dir():
    raise SystemExit("请填写已存在的目录绝对路径")
print("目标目录", folder.resolve())
print("对应挂载", filesystem(folder).get("findmnt", "请用 findmnt 核实"))
if shutil.disk_usage(folder).free < (6 << 30) + (256 << 20):
    raise SystemExit("可用空间不足 6.25 GiB")
with Scratch(folder, 1 << 20, 2) as disk, buffer(1 << 20) as buf:
    disk.prime(buf)
print("O_DIRECT SSD test passed!")
PY
```

## 6. 跑完整实验

看到 `O_DIRECT SSD test passed!` 后执行。完整实验不加 `--quick`。

```bash
python3 -u run_b200.py \
  --ssd-dir "${SSD_DIR:?请先设置 SSD_DIR}" \
  --warmup 3 \
  --steps 20 \
  --runs 3 \
  --stress-batch 64 \
  --serve 8765
```

| 序列长度 | 单卡 Batch | Loop | 实验内容 |
| ---: | ---: | ---: | --- |
| 1,024 | 4 | 4 | Exp 1，检查 loss、梯度和采集开销 |
| 1,024 | 16 | 4 | Exp 1 + Exp 2，主实验 |
| 16,384 | 1 | 4 | Exp 1 + Exp 2，等 token 长序列对照 |
| 1,024 | 64 | 4 | Exp 1 + Exp 2，显存和 I/O 压力测试 |

Exp 1 执行完整训练步并采集 96 个逻辑层的激活时间线。Exp 2 用临时文件实测磁盘性能并按时间线回放。报告中的 GPU 等待和显存降幅是回放估算值。某组显存不足时，先检查 `baseline.csv` 和对应目录的 `status.json`。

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

批处理作业可省略第 6 步的 `--serve 8765`，让作业结束后释放计算资源。随后在能读取结果的机器上运行本节命令。
