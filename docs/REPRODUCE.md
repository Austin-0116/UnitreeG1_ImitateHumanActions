# 从原视频到 G1 参考轨迹

[项目首页](../README.md) · [环境](ENVIRONMENT.md) · [模型](MODEL_WEIGHTS.md)

以下命令使用 Bash。按首页完成克隆后，在仓库根目录执行以下命令。第 1、2 节可直接使用已提交的成果，第 3 节起需要模型和额外存储空间。

```bash
conda activate vm1rs
cd VideoMimic/real2sim
q=demo_data/quality_checks
d=$q/g1_batch
```

## 1. 核对 21 组交付数据

从 `demo_data/retarget/<序列名>/` 读取文件。若系统没有保留符号链接，可在独立目录解压 [G1-21.zip](../VideoMimic/real2sim/demo_data/quality_checks/g1_batch/G1-21.zip)，直接按序列名访问。

```bash
python - <<'PY'
from pathlib import Path
import csv, h5py, numpy as np
base = Path("demo_data")
with (base/"quality_checks/g1_batch/G1-21.csv").open(encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
assert len({r["sequence"] for r in rows}) == len(rows) == 21
total = 0
for row in rows:
    folder = base/"retarget"/row["sequence"]
    with h5py.File(folder/"retarget_poses_g1.h5") as f:
        q = f["joints"][:]
        fps = float(f.attrs["fps"])
        lo, hi, _ = f["limits"][:].T
        assert q.shape == (int(row["frames"]), 23) and np.isfinite(q).all()
        assert abs(fps - float(row["fps"])) < 1e-5
        assert ((q >= lo - 1e-8) & (q <= hi + 1e-8)).all()
        assert (abs(np.diff(q, axis=0)) * fps <= f["speed_cap"][:] + 1e-8).all()
        total += len(q)
assert total == 19699
print(len(rows), total)
PY
```

预期输出 `21 19699`。HDF5 的 `joint_names` 属性给出列顺序。`raw_joints`、`limited_joints`、`smoothed_joints` 和 `joints` 分别保存原始、约束求解后限幅、平滑和最终限速的角度，单位 rad。`root_quat` 顺序为 xyzw。`contacts` 是人体接触估计，批量结果另有 `support` 表示机器人支撑假设。P01 下蹲走单独流程，读取可选字段前先检查其存在性。

## 2. 只重算一段 G1 轨迹

下面的示例将输入和脚本复制到临时目录。它只重算关节逆运动学，便于在不覆盖原成果的情况下检查环境。保持当前工作目录为 `real2sim`，求解器会从这里读取 URDF 与关节顺序。

```bash
q=demo_data/quality_checks
trial=$(mktemp -d)
mkdir "$trial/P02_hello"
cp "$q/g1_batch/solve.py" "$trial/"
cp "$q/g1_batch/P02_hello/"{gravity_calibrated_keypoints.h5,correction.npz} "$trial/P02_hello/"
python "$trial/solve.py" P02_hello
echo "$trial/P02_hello"
python - "$trial" <<'PY'
import h5py, numpy as np, sys
from pathlib import Path
name = "P02_hello/retarget_poses_g1.h5"
with h5py.File(Path(sys.argv[1])/name) as a, h5py.File(Path("demo_data/retarget")/name) as b:
    print("最大关节角差 (rad)", np.max(abs(a["joints"][:] - b["joints"][:])))
PY
```

3080 上复算的 1,122 帧最大关节角差为 0 rad。这里仅比较 `joints`，批处理末尾还会校正根节点高度和四元数符号。

## 3. 准备从头重算的副本

**使用新的克隆副本。** 后续脚本会写入同名报告、轨迹及压缩包，CPU 队列也会在校验后清理部分临时文件。完成 [环境配置](ENVIRONMENT.md) 和 [权重检查](MODEL_WEIGHTS.md)，重新执行本页开头的环境与目录命令。

仓库带有上次运行的 JSON 报告。部分脚本把报告当作完成标记，即使逐帧数据缺失也会跳过。下面只在新克隆中移走这些报告，保留原文件供比较。

```bash
baseline=$(mktemp -d)
for file in "$q"/P02_P04_{sam,vitpose}/P0?_*.json \
            "$q"/P02_P04_3d/P0?_*/stats.json "$q"/P01_vimo/*/stats.json; do
    test -f "$file" || continue
    mkdir -p "$baseline/$(dirname "$file")"
    mv "$file" "$baseline/$file"
done
echo "$baseline"
mkdir -p demo_data/{input_images,input_masks,input_2d_poses,input_3d_meshes,input_contacts,input_megasam,output_megahunter_human_and_points}
```

### 抽帧与人体分割

P01 的三个别名指向 `videos/` 下的原片。P02 至 P04 各有独立目录。抽帧脚本的起止帧从 0 开始，两端都包含，输出 JPEG 从 `00001.jpg` 开始。P02 至 P04 的批处理会核对帧数、尺寸与文件名。

```bash
python "$q/P02_P04_frames/extract.py"
for pair in hello:1906 xiadun:329 zhuanti:1310; do
    seq=P01_${pair%:*}
    n=${pair#*:}
    python utilities/extract_frames_from_video.py --video-path "demo_data/videos/$seq.mp4" \
        --output-dir "demo_data/input_images/$seq/cam01" --start-frame 0 --end-frame "$((n-1))"
    PYTHONPATH="$HOME/.cache/vm_stage0/pydeps:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 \
        python "$q/P01_full/stream_sam2.py" --video-dir "demo_data/input_images/$seq/cam01" \
        --output-dir "demo_data/input_masks/$seq/cam01" --offload-video-to-cpu
done
bash "$q/P02_P04_sam/run.sh"
```

检查每段 `input_masks/<序列>/cam01/meta_data.json` 与分割预览，确认主体全程一致。原批次的 P02 下蹲出现过其他实例。仅当人工确认 ID 1 是示教者且需要去除其他实例时，在 `$q/P02_P04_sam` 内运行 `python keep_subject.py P02_xiadun`，再回到 `real2sim` 执行 `python "$q/P02_P04_sam/check.py" P02_xiadun`。

### 二维观测、三维人体和接触

```bash
bash "$q/P01_vitpose/extract.sh" hello xiadun zhuanti
bash "$q/P02_P04_vitpose/run.sh"
for src in demo_data/input_images/P0{2,3,4}_*; do
    python "$q/P02_P04_vitpose/check.py" "$(basename "$src")"
done
python "$q/P01_vimo/run.py"
bash "$q/P01_bstro/start.sh"
bash "$q/P02_P04_3d/run_all.sh"
```

逐段检查 `input_2d_poses` 的 JSON、`input_3d_meshes` 的 SMPL 参数、`input_contacts` 的接触文件和各自的帧数。VIMO 估计人体姿态与相机平移，脚本将三维关节投影回图像，与 ViTPose 的肩、肘、腕、髋、膝、踝观测比较。保留每段 `projection.npz` 供后续优化评估。

## 4. 恢复尺度、优化人体并对齐地面

单目图像中的远近和人体大小存在歧义。脚本用示教者身高约束 SMPL 模板形状，再结合深度、相机估计、关键点重投影和时间平滑优化世界坐标。拍摄时各段机位可能不同，手机高度未知，内参尚未实测标定。重投影误差衡量二维一致性，绝对深度仍有不确定性。

### P01 下蹲与两段长视频

```bash
python "$q/P01_opt/height.py"
bash "$q/P01_megasam/full.sh"
bash "$q/P01_opt/full.sh"
python "$q/P01_opt/eval.py" "$q/P01_opt/full"
for task in scene shoes ground; do python "$q/P01_opt/$task.py"; done
bash "$q/P01_long/reconstruct.sh"
bash "$q/P01_long/dense.sh"
bash "$q/P01_long/queue.sh"
```

下蹲使用 329 帧和 1.80 m 身高；`shoes.py` 的图像裁剪区域对应这段原片。两段长视频复用 P01 的体型参数，先稀疏重建再恢复逐帧结果。若下蹲全帧重建显存不足，查看 `P01_megasam` 的缓存与分段脚本，先核对已有缓存和输入范围。历史启动脚本可能依赖旧日志或进程号。

### P02 至 P04

```bash
python "$q/P02_P04_opt/height.py"
python "$q/P02_P04_opt/contact.py"
```

在两个终端中分别激活 `vm1rs` 并进入 `VideoMimic/real2sim`，同时启动以下任务。GPU 队列使用独立的 `vm1recon` 解释器。积压两项或磁盘可用空间不足 16 GB 时它会等待，CPU 任务负责消费 `ready` 标记。

```bash
# 终端 A
bash demo_data/quality_checks/P02_P04_opt/gpu.sh
```

```bash
# 终端 B
JAX_PLATFORMS=cpu python -u demo_data/quality_checks/P02_P04_opt/cpu.py
```

等待 18 个序列均有 `verified`，核对各段 `check.npz` 与 `stats.json`。CPU 优化采用最长 352 帧窗口、320 帧步长。例：`P02_hello` 的人体优化平均重投影误差从 23.16 px 降为 18.00 px。汇总表的 `before_ground_px` 与 `after_ground_px` 对比的是随后的地面对齐步骤，二者的比较阶段不同。

## 5. 重定向、检查与打包

回到已设置 `q`、`d` 的终端。`g1_batch/list` 固定列出 20 段，P01 下蹲由 `P01_g1/support` 独立处理。先完成全部人体优化，再按顺序执行。

```bash
for task in solve mapping balance; do python "$q/P01_g1/support/$task.py"; done
python "$d/ground.py" $(cat "$d/list")
bash "$d/run.sh"
bash "$d/audit.sh"
bash "$d/step.sh"
python "$d/finalize.py"
python "$d/package.py"
```

检查各段 `solve.log` 和 `audit.json`，确认没有失败或遗留旧结果。踏步单独处理左右足支撑。求解器按 URDF 限幅，以 σ = 1.5 帧做高斯平滑，再把相邻帧角度变化限制在 `min(关节速度上限, 6 rad/s) / fps`。重新执行第 1 节，并查看 `angles.csv`、`curves.png`、`balance.csv` 与 `G1-21.csv`。打包脚本会检查抽帧数，并对原始 21 段和总帧数做断言；P01 下蹲的地面对齐误差来自脚本内的固定记录，重算后要与新数据核对。

## 6. 新增示教者或动作

例如将新视频放在 `demo_data/videos/P05/P05_hello.mp4`，在 `capture_info/P05.md` 记录身高（m）、体重（kg）、镜头、机位、距离、帧率与旋转信息。先用 `ffprobe` 确定帧数和抽帧区间。沿用 `P05_hello/cam01` 组织逐帧数据。

现有批处理绑定了人员编号、动作名、身高和帧数。扩展前同步调整抽帧字典、分割与姿态脚本的目录匹配、身高表、GPU 与 CPU 队列、接触判定、`g1_batch/list` 和打包断言。新机位还需核对地面与足部区域。先跑一段并目视检查遮挡、动作峰值和足部漂移，再批量处理。
