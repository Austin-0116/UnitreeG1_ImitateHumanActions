# 运行环境与版本核对

[项目首页](../README.md) · [模型清单](MODEL_WEIGHTS.md) · [复现步骤](REPRODUCE.md)

## 先选任务

| 任务 | 环境 | 3080 上的实际版本 |
| --- | --- | --- |
| 查看 CSV、图片 | 表格软件、图片查看器 | 可直接解压 G1-21.zip |
| 读 HDF5、检查轨迹 | `vm1rs` 或单独安装 NumPy 与 h5py | Python 3.12.16，NumPy 2.5.5，h5py 3.16.0 |
| SAM 2、ViTPose、VIMO、BSTRO、人体优化、G1 逆运动学 | `vm1rs` | PyTorch 2.5.1+cu124，torchvision 0.20.1+cu124，SciPy 1.18.1，SMPL-X Python 包 0.1.28，MMCV 1.3.9，MMPose 0.24.0，JAX 与 jaxlib 0.12.1 |
| MegaSaM 深度和相机重建 | `vm1recon` | Python 3.10.22，PyTorch 2.0.1，CUDA 11.8，torchvision 0.15.2，NumPy 1.26.4，SciPy 1.15.2 |
| 可选场景网格化 | `nksr` | Python 3.10.22，NKSR 1.0.3，PyTorch 2.7.0+cu128 |
| G1 仿真 | `isaacsim51` | Python 3.11.18，Isaac Sim 5.1.0.0，Isaac Lab 2.3.2，PyTorch 2.7.0+cu128 |

实测主机为 Ubuntu 24.04.5 LTS，GeForce RTX 3080，显存 20,480 MiB，驱动 580.196.07。CUDA 列表示 PyTorch 构建版本。处理 21 段数据时项目目录约 103 GB，包含中间结果。新机器需另外预留环境、下载包和运行时临时空间。

## 在 3080 上继续使用

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate vm1rs
cd ~/UnitreeG1_ImitateHumanActions/VideoMimic/real2sim
python -c "import torch, numpy, h5py, smplx, jax; print(torch.__version__, torch.cuda.is_available())"
conda run -n vm1recon python -c "import torch, scipy; print(torch.__version__, torch.version.cuda, scipy.__version__)"
ffprobe -version | head -1
```

分割脚本在单个进程内优先加载 `~/.cache/vm_stage0/pydeps`。其中 transformers 为 4.48.3，tokenizers 为 0.21.4，huggingface_hub 为 0.30.2。只在分割时启用该路径，避免覆盖重建环境中的依赖。

## 在新机器上搭建

先按 [首页](../README.md) 克隆并拉取 LFS 与子模块。下面使用 Bash，从仓库根目录开始。确保系统提供 Conda、Git LFS、FFmpeg、unzip 和 flock。

```bash
cd VideoMimic/real2sim
conda create -n vm1rs python=3.12 -y
conda activate vm1rs
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --target "$HOME/.cache/vm_stage0/pydeps" \
  transformers==4.48.3 tokenizers==0.21.4 huggingface_hub==0.30.2
```

随后按 [上游安装步骤](../VideoMimic/real2sim/docs/2_setup.md) 完成 SAM 2、ViTPose、VIMO、BSTRO、JAX 与相关扩展安装。已有 `third_party` 目录的依赖直接在现有路径安装，保留本项目的 ViTPose 修改。对照上表检查实际导入版本。上表记录关键包版本，完整的传递依赖仍由安装器解析。

```bash
# 在 real2sim 下创建第二个环境
(cd third_party/megasam-package && conda env create -f environment.yml)
conda activate vm1recon
python -m pip install -r requirements.txt
```

继续按上游说明的 MegaSaM 部分安装 torch-scatter、匹配 PyTorch 2.0.1 的 xformers，编译 `third_party/megasam-package/base` 的 DROID-SLAM 扩展。检查 CUDA 11.8 工具链和编译器路径。批处理脚本直接调用 `~/miniconda3/envs/vm1recon/bin/python`，使用其他 Conda 前缀时，先用 `conda env list` 定位并调整脚本。随后完成 [模型校验](MODEL_WEIGHTS.md)。

## Isaac Lab 的两个路径

仓库 [IsaacLab/VERSION](../IsaacLab/VERSION) 与服务器独立安装的 `~/IsaacLab_2.3.2/` 都使用 `v2.3.2`，源提交 `37ddf626871758333d6ed89cf64ad702aef127d0`。3080 的 `isaacsim51` 从独立目录导入。新机器可在装好 Isaac Sim 5.1.0.0 的 Python 3.11 环境里，从项目根目录进入 `IsaacLab`，执行 `./isaaclab.sh --install` 安装本仓库版本。

```bash
conda activate isaacsim51
python - <<'PY'
from importlib import metadata, util
from pathlib import Path
module = Path(util.find_spec("isaaclab").origin).resolve()
root = next(p for p in module.parents if (p / "VERSION").is_file())
print("Isaac Sim", metadata.version("isaacsim"))
print("Isaac Lab", (root / "VERSION").read_text().strip(), root)
PY
```

`pip show isaaclab` 显示的是 Python 扩展版本。核对仓库发行版本时读取实际导入路径上方的 `VERSION` 文件。仿真环境独立于视频提取流程。
