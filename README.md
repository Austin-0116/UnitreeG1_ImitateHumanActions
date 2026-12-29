# 从单目视频到宇树 G1 动作模仿

本项目从手机拍摄的单人视频中恢复三维人体动作，将动作映射到宇树 G1 的 23 个关节，生成可供仿真回放和模仿学习使用的参考轨迹。当前交付到离线重定向与数据检查阶段。训练策略与真机执行需要后续验证。

**4 位示教者 · 21 段视频 · 19,699 帧 · 6 类动作**

| 示教者 | 动作 | 视频数 |
| --- | --- | ---: |
| P01 | 挥手、下蹲、转体 | 3 |
| P02、P03、P04 | 挥手、下蹲、转体、举手、飞吻、踏步 | 各 6 |

## 从哪里开始

- **查看成果**　下载 [G1-21.zip](VideoMimic/real2sim/demo_data/quality_checks/g1_batch/G1-21.zip)，解压后按序列查看关节角曲线、CSV 和 HDF5。[汇总表](VideoMimic/real2sim/demo_data/quality_checks/g1_batch/G1-21.csv) 每行对应一段视频。
- **理解关节映射**　对照 [人体与 G1 关节对应表](VideoMimic/real2sim/demo_data/quality_checks/P01_g1/support/P01-G1-mapping.csv) 和 [关节顺序](VideoMimic/real2sim/demo_data/g1_joint_analysis/vm_order.json)。单臂用肩部 3 轴和肘部 1 轴拟合上臂与前臂方向。腕点参与定位，掌心旋转与手指动作无法独立表达，飞吻和挥手会损失手部细节。
- **复核或重算**　按 [复现步骤](docs/REPRODUCE.md) 检查全部轨迹，或从已校正的三维关键点重算一段。处理原视频前先准备 [运行环境](docs/ENVIRONMENT.md) 和 [模型资源](docs/MODEL_WEIGHTS.md)。

### 下蹲示例 · P01

![下蹲关节角约束前后曲线](VideoMimic/real2sim/demo_data/quality_checks/P01_g1/support/P01-G1-curves.png)

## 数据怎么流动

1. **采集与抽帧**　按视频保存帧率、旋转信息、拍摄条件及示教者身高。见 [采集记录](VideoMimic/real2sim/demo_data/capture_info)。
2. **人体估计**　Grounding DINO 与 SAM 2.1 提取人体，ViTPose 提供二维观测，VIMO 估计 SMPL 姿态与体型，BSTRO 估计足部接触。
3. **三维优化**　结合深度、相机估计和身高约束恢复尺度，用二维重投影与时间连续性校正轨迹，再对齐地面。
4. **G1 重定向**　用逆运动学拟合骨段方向，应用角度限制、平滑和速度限制。汇总表中最终角度越界和超速计数均为 0，仍有 8 帧双足接触标记均为空。静态支撑检查无法验证动态平衡。

## 获取项目

在 Linux 上安装 Git LFS 后执行。视频由 LFS 管理，第三方依赖包含 Git 子模块。

```bash
git lfs install
git clone --branch main --recurse-submodules https://github.com/Austin-0116/UnitreeG1_ImitateHumanActions.git
cd UnitreeG1_ImitateHumanActions
git lfs pull
git lfs fsck
```

| 目录 | 内容 |
| --- | --- |
| [VideoMimic/real2sim](VideoMimic/real2sim/) | 视频处理、三维重建、人体优化及重定向 |
| [demo_data/videos](VideoMimic/real2sim/demo_data/videos/) | P01 的原片与别名，P02 至 P04 的分人目录 |
| [demo_data/retarget](VideoMimic/real2sim/demo_data/retarget/) | 每段动作的统一入口，使用相对符号链接 |
| [demo_data/quality_checks](VideoMimic/real2sim/demo_data/quality_checks/) | 本项目的分阶段脚本、质量报告和成果实体文件 |
| [IsaacLab](IsaacLab/) · [unitree_sdk2_bindings](unitree_sdk2_bindings/) | 仿真源码与机器人接口。服务器实际使用的 Isaac Lab 版本见环境文档 |

仓库保存源码、配置、原视频与最终成果。逐帧缓存、完整场景点云和预训练权重需在处理机器上准备。第三方代码与模型的使用条件见各自上游说明。
