# 第三方代码和模型说明 · 2026-12-26

项目根目录的 MIT 许可适用于本项目自有部分。以下第三方文件和衍生部分保留各自的许可。分发时请一并保留本说明、源文件声明和 `third_party/unitree/` 下的许可文件。

## Unitree Robotics · unitree_sim_isaaclab · Apache-2.0

Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.

上游版本 [e805fe11aa07f297d174f12c2ab07bbae9a57cde](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e805fe11aa07f297d174f12c2ab07bbae9a57cde/README.md)。
随附 [上游声明](third_party/unitree/unitree_sim_isaaclab.LICENSE) 和 [Apache 2.0 全文](third_party/unitree/Apache-2.0.txt)。该提交未见根目录 NOTICE。

| 上游 | 本项目用法 |
|---|---|
| [tools/arm_ik.py](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e805fe11aa07f297d174f12c2ab07bbae9a57cde/tools/arm_ik.py) | third_party/unitree/arm_ik.py 原样保留，Git blob d1ff2c1ba800577d591a73469ff610abb3ac60ee。运行时显式传 G1 双臂 URDF 路径。 |
| [tools/g1_keyboard_teleop.py](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e805fe11aa07f297d174f12c2ab07bbae9a57cde/tools/g1_keyboard_teleop.py#L56-L61) 和 [闭合比例](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e805fe11aa07f297d174f12c2ab07bbae9a57cde/tools/g1_keyboard_teleop.py#L141-L147) | simulation/unitree_motion.py 采用 Dex3 双手握拳角度、比例控制和腕前 0.10 m 控制点。 |
| [g1_29dof_state.py](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e805fe11aa07f297d174f12c2ab07bbae9a57cde/tasks/common_observations/g1_29dof_state.py) 和 [action_provider_dds.py](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e805fe11aa07f297d174f12c2ab07bbae9a57cde/action_provider/action_provider_dds.py) | 按官方身体与两只手的独立顺序组织名称。适配本地 USD，运行时重排，增加限位、平滑插值和编码器校验，省去键盘与 DDS 通信。 |

上游仓库列出 Isaac Lab、Isaac Sim、pyzmq 和 unitree_sdk2_python 等依赖。本项目只接入上述控制代码，未内置完整上游环境、训练策略或数据集。

## Unitree Robotics · unitree_ros · BSD-3-Clause

Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

[机器人描述](https://github.com/unitreerobotics/unitree_ros/blob/be7cab11443e37044c0b548a1073b0012f411133/robots/g1_description/g1_29dof_mode_15.urdf) · [许可原文](third_party/unitree/unitree_ros.LICENSE)。
提交 be7cab11443e37044c0b548a1073b0012f411133。third_party/unitree/g1_arms.urdf 从该文件裁剪，仅保留躯干到双腕的 14 个关节及空连杆，删除网格、物理和视觉内容。仅供运动学计算。simulation/calibration.py 也参考此型号的安装几何。

## 外部运行环境

Isaac Sim、Omniverse Kit、PhysX、OpenUSD 和 NVIDIA 资产服务中的 `Isaac/Robots/Unitree/G1/g1.usd` 由用户的仿真环境提供。Python、NumPy、Pillow 与 OpenCV 由运行环境提供。未将这些软件包、USD、纹理、模型权重或服务凭证纳入项目第三方源码目录。复制这些材料前另核对对应版本及资产条款，参见 [Isaac Sim](https://github.com/isaac-sim/IsaacSim) 和 [NVIDIA 附加材料许可](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/)。

## 行走策略 · Unitree Robotics · unitree_rl_lab · Apache-2.0

- [固定提交 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md) 中的 [G1 29 DOF velocity v0 ONNX](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx) 与 [部署参数](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml) 原样放在 `third_party/unitree_rl_lab/`，保留 [上游 LICENCE](third_party/unitree_rl_lab/LICENCE)。此提交未见根目录 NOTICE。权重 SHA-256 为 `610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f`。
- 新增的 simulation/locomotion.py、simulation/walk_skills.py 使用已训练策略。复用部署参数中的观测、动作、关节映射和驱动配置，物理步长参考 [训练设置](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py)。本地适配包括仿真 IMU、双手版索引、速度计划、足底碰撞、停步与反馈。未重新训练。
- 足底碰撞球与腿部几何取自本文件上列 unitree_ros 的 G1 29 DOF mode 15 URDF，沿用其 BSD-3-Clause 许可。Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics"). All rights reserved.
- ONNX Runtime 及 PyYAML 来自本机 Isaac Sim 环境。未分发推理引擎、DDS 或实机驱动。

## 静态地图路径规划

`simulation/navigation.py` 调用本机 Isaac Sim Python 环境的 SciPy，用 [maximum_filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.maximum_filter.html) 扩张障碍栅格，用 [dijkstra](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.dijkstra.html) 计算路径。项目自行实现地图构建、路段合并、里程跟踪与停止检查。仓库不分发 SciPy 源码或二进制文件。
