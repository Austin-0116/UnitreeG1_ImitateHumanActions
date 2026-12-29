# 模型与权重清单

[项目首页](../README.md) · [环境](ENVIRONMENT.md) · [复现](REPRODUCE.md)

下面的路径相对于 `VideoMimic/real2sim/`。仅查看已有 G1 轨迹，或使用已校正关键点做离线逆运动学时，可以跳过本页。以下文件用于从原视频重新推理。

## 各阶段需要什么

| 阶段 | 模型与输入输出 | 文件或配置 |
| --- | --- | --- |
| 目标定位 | Grounding DINO Tiny 根据图像与文本定位人物 | Hugging Face 快照见下表 |
| 视频分割 | SAM 2.1 Hiera Large 将提示与视频帧转为掩码、人物框 | `assets/ckpt_sam2/sam2.1_hiera_large.pt`，SAM 2 包内 `configs/sam2.1/sam2.1_hiera_l.yaml` |
| 二维姿态 | ViTPose Huge WholeBody 根据人物框估计关键点与置信度 | `assets/checkpoints/vitpose_huge_wholebody.pth`，`assets/configs/vitpose/ViTPose_huge_wholebody_256x192.py` |
| 人体恢复 | VIMO 从连续图像估计人体姿态、形状和相机参数 | `assets/checkpoints/vimo_checkpoint.pth.tar`，`assets/configs/config_vimo.yaml` |
| 人体几何 | SMPL 中性体型模型把形状和旋转转换为网格及关节 | `assets/body_models/smpl/` 与 `smpl_J_extra_for_vimo/`，两个目录均需保留 |
| 接触估计 | BSTRO 估计网格顶点接触概率，按足部区域汇总 | `assets/checkpoints/hsi_hrnet_3dpw_b32_checkpoint_15.bin`，`assets/configs/bstro_hrnet_w64.yaml` |
| 深度 | Depth Anything ViT-L/14、UniDepth V2 提供单目深度线索 | `assets/checkpoints/depth_anything_vitl14.pth` 和下表快照 |
| 相机与场景 | RAFT 估计光流，MegaSaM 联合估计相机运动与场景结构 | `assets/ckpt_raft/raft-things.pth`，`assets/checkpoints/megasam_final.pth` |

## 在新机器上恢复

1. 在项目根目录执行 `git submodule update --init --recursive`。进入 `VideoMimic/real2sim`，保留仓库里的五个配置文件。
2. [项目下载脚本](../VideoMimic/real2sim/download_gdrive_data.sh) 指向 [VideoMimic 资源包](https://huggingface.co/datasets/Hongsuk/VideoMimic-Real2Sim-assets)。先下载到临时目录，逐项核对并补齐缺件。上游包的内容可能随版本变化。SMPL 文件可从 [SMPL 官网](https://smpl.is.tue.mpg.de/) 按许可获取，SAM 2.1 可参考 [SAM 2 发布页](https://github.com/facebookresearch/sam2)。同名模型需核对下方摘要。
3. 下载下表两个快照。首次联网准备时关闭离线模式。批处理脚本会指定 `HF_HUB_OFFLINE=1`，需让对应环境能从默认缓存读取模型。
4. 带 `--localhub` 的深度脚本还会加载 [DINOv2 源码](https://github.com/facebookresearch/dinov2)。将完整源码目录放在 `torchhub/facebookresearch_dinov2_main/`，入口为 `hubconf.py`。服务器未记录这一份源码的 Git 提交号，入口文件摘要见下文。

```bash
# 在 real2sim 下执行，下载过程在独立目录内完成
stage=$(mktemp -d)
(cd "$stage" && bash "$OLDPWD/download_gdrive_data.sh")
find "$stage" -type f | sort
# 若解压后的根目录为 assets，仅补齐缺少的文件
if test -d "$stage/assets"; then cp -rn "$stage/assets/." assets/; fi
```

| 模型 | 3080 上的快照版本 |
| --- | --- |
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| [UniDepth V2](https://huggingface.co/lpiccinelli/unidepth-v2old-vitl14) | `662e7e00aaed5f02f83c71c33ee42ddd02e978f2` |

```bash
conda activate vm1rs
unset HF_HUB_OFFLINE
python - <<'PY'
from huggingface_hub import snapshot_download
for repo, revision in [
    ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    ("lpiccinelli/unidepth-v2old-vitl14", "662e7e00aaed5f02f83c71c33ee42ddd02e978f2"),
]:
    snapshot_download(repo, revision=revision)
    snapshot_download(repo, revision="main", local_files_only=True)
PY
```

脚本默认按 `main` 查找模型。若固定版本已下载但离线查找失败，检查缓存的 `refs/main`。可在独立复现副本中给对应 `from_pretrained` 调用显式传入表中的 `revision`，并用相同版本做离线检查。若默认版本与表中不同，同样应指定版本。

## SHA-256 校验

以下清单从 3080 实际文件生成，涵盖 15 个模型及辅助文件、5 个配置、DINOv2 入口和两个快照的主权重。下载残片 `.part` 不参与校验。下面的命令直接读取本页末尾清单，出现 `FAILED` 时按文件路径查找差异。

```bash
awk '/^<!-- sha-start -->$/{on=1;next} /^<!-- sha-end -->$/{on=0} on && /^[0-9a-f]+  /' ../../docs/MODEL_WEIGHTS.md |
  sed "s|  HF_CACHE/|  ${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}/|" |
  sha256sum -c -
```

<!-- sha-start -->
```text
4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688  assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
cc968ea4f9855571e82f90203280836b01f13ee42a8e1b89d8d580b801242a89  assets/body_models/smpl_J_extra_for_vimo/J_regressor_extra.npy
6fd6dd687800da946d0a0492383f973b92ec20f166a0b829775882868c35fcdd  assets/body_models/smpl_J_extra_for_vimo/smpl_mean_params.npz
98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42  assets/body_models/smpl_J_extra_for_vimo/SMPL_NEUTRAL.pkl
40dfaa71fcc7eed6966a6ed046311b7e8ea0eb9a5172b298e3df6fc4b6ec0eb0  assets/body_models/smpl/J_regressor_extra.npy
1835d64133d5f66bd80a814ab1c1dc0900ef01950f568320acf5f9390c1f2c8c  assets/body_models/smpl/J_regressor_h36m_correct.npy
5683b656d9acd7f1558db832527beb0cc6b3b45388cf41a7979dab52e2c57477  assets/body_models/smpl/mesh_downsampling.npz
0af78b5c581a225998b4804b4c9dd8351e155b34253947eb2541160852105ab8  assets/body_models/smpl/smpl_vert_segmentation.json
6c6a383e33e51c5fdfbf31e7ebcda943973a9e6a1cbef1564afe58d7f2e8fe63  assets/checkpoints/depth_anything_vitl14.pth
20fdb1dcc2ae226cd26f162f2c4d8a54acecba1d14c4c56c2762b653d204c261  assets/checkpoints/hsi_hrnet_3dpw_b32_checkpoint_15.bin
f386b79d7cf41ac3c339ec4364a40378a1529a9cee74271bedf5eb10e43e748a  assets/checkpoints/megasam_final.pth
197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0  assets/checkpoints/vimo_checkpoint.pth.tar
b0555e1e2392e6a2be2d9265368f344d70ccbfd656ad480aa5c1de2e604519c9  assets/checkpoints/vitpose_huge_wholebody.pth
fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1  assets/ckpt_raft/raft-things.pth
2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318  assets/ckpt_sam2/sam2.1_hiera_large.pt
a9f7fd8329245f867beca9527fce27fe71dac1a35b76815a98d7768734b2aab3  assets/configs/bstro_hrnet_w64.yaml
16c4011fd3e03ba931b73846a8810a9cb6dc1107cd17165879c372de263ea9c3  assets/configs/config_vimo.yaml
8c73971296517eadef6b7df6de92eb8943119cb467b3f4d488a6e062470cf179  assets/configs/vitpose/coco_wholebody.py
b1088697f0351ceb359738385ec256ac61ddf64313e96a6d3b4dc15e0e4b50bd  assets/configs/vitpose/default_runtime.py
996efe3d2c1e7b3b45bbf749ebeb5684267e42ebd83c6fd43442cd424e93e7fd  assets/configs/vitpose/ViTPose_huge_wholebody_256x192.py
c1f5090e78ff940b72c076d2bf9c0310d1707c946b3d10e2d6f2b0bdf56a6f64  torchhub/facebookresearch_dinov2_main/hubconf.py
1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3  HF_CACHE/models--IDEA-Research--grounding-dino-tiny/snapshots/a2bb814dd30d776dcf7e30523b00659f4f141c71/model.safetensors
13952af59d28d21d4de5873f8b8bf6d679c5dd031dbf7f9e5818cbeca579f6af  HF_CACHE/models--lpiccinelli--unidepth-v2old-vitl14/snapshots/662e7e00aaed5f02f83c71c33ee42ddd02e978f2/model.safetensors
```
<!-- sha-end -->
