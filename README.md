# G1-Interactive-Manipulation
A contact-aware robotic manipulation project using Unitree G1 in NVIDIA Isaac Sim, exploring inverse kinematics, autonomous button pressing, contact feedback, and failure recovery for agentic humanoid robots.

## 16  统一技能 API、绕障与放回

[技能手册与可直接运行的 JSON 示例](SKILLS.md) 涵盖桌面、双臂、教学目标、行走、导航和桌下六个场景。根目录的 PDF 和 HTML 用于回顾基础课程，新增接口以技能手册为准。

保留 `DEMO = "agent"`，按 Ctrl + F5 后输入 `7` 测试已知地图绕障，或输入 `8` 看 G1 夹起红方块后放回、松手、撤臂并站起。`8 chat` 支持本地逐步确认。这些模式均无需模型。使用 `python -m simulation.evaluate` 汇总本地实验。

Isaac Sim 在本机运行。可选视觉模型通过本机 SSH 隧道连接，端口和模型名由 `G1_VLM_PORT`、`G1_VLM_MODEL` 设置。普通自然语言用于桌面任务，桌下任务加 `shelf ` 前缀。服务需支持图像输入并按约定返回 JSON。没有启动服务时请用编号或 JSON。

## 15  走到桌前，蹲下夹取红方块

保留 `DEMO = "agent"`，按 Ctrl + F5。在终端输入 `6` 自动运行，或输入 `6 chat` 后在当前对话请助手逐步查看画面并确认。两种方式使用同一组预定技能，均无需 API 密钥。

1. 用 Unitree 行走策略按时间标定前进约 1 m、左转约 90°、再前进约 1 m。每段停稳后检查支撑足里程估计和 IMU 朝向。转向会有平移，转速指令 0.90 rad/s 超出部署配置的 0.20 rad/s，仅用于这个平地仿真。
2. 腰部前倾带动头部相机向下看。OpenCV 找出唯一的红色区域，结合深度、相机标定、IMU 和编码器定位。下蹲后再观察一次，用站立时的顶面估计高度，用下蹲后的近景更新水平位置。场景和相机设置见 `simulation/pick_scene.py`、`simulation/vision.py`。
3. 右臂 IK 让张开的 Dex3 对准桌下搁板上的 7.8 cm、65 g 方块。三指接触后抬手，检查 2 秒内 20 个采样点是否仍有三指接触、搁板是否卸载、手部是否升高超过 4 cm。只验证这一种方块和场景。

任务 6 在 CPU 上运行单机物理和行走策略，显卡负责渲染和 RGB-D。控制频率保持 50 Hz，物理频率保持 200 Hz。转弯前后分别收步 0.80 秒和 0.62 秒，左转 4.04 秒，随后在前进中略向右修正。含起步和桌前停稳共 12.42 秒仿真时间。实际用时见 `result.json` 里的 `walk_wall_s`，单位为秒，分段记录初始站稳、第一段、转弯、第二段。各段含随后的收步，排除启动、保存截图和等待聊天回复。想连续观看请用 `6`。

每次结果保存在 `outputs/pickup/<本次编号>/`。查看 `result.json` 的 `status`、`reason` 和接触力。成功为 `lifted`，中断为 `stopped`。侧面照片 `before_lift.png`、`lifted.png` 和全景 `overview.png` 仅供核验。聊天模式下，查看 `pending.json` 指向的头部图像，在 300 秒内写入同目录的 `<id>.json`，内容为 `{"id":"本次请求编号","skill":"本次 step 的值"}`。用 `stop` 可中止，超时或不匹配也会中止。当前对话通过本地文件逐步确认，未自动连接云端模型。

## 14  用官方预训练策略行走

保持 `DEMO = "agent"`。Ctrl + F5 后输入以下内容，也可设置环境变量 `G1_TASK`。仅在独立的空旷平地仿真中运行。地面网格每格 0.5 m，橙线指向启动时的正前方。

| 输入 | 动作 |
|---|---|
| `5` | 前进、后退、左移、右移、左转、右转，每段之间停步 |
| `5 前进 左转 前进` | 按顺序执行，速度方向以当时的身体朝向为准 |
| `5 w s a d q e x` | 等价的简写，分别表示前进、后退、左移、右移、左转、右转、停步 |

用空格分隔，最多 8 段。每段默认 2 秒，移动后用零速度指令收步 1.5 秒，仍用策略维持平衡。左右转均沿小弧线向前走。这里的停步是计划中的动作，窗口关闭会中断仿真。

- `simulation/walk_skills.py` 组装计划。可在代码中传入 `[walk_forward(), move_sideways("left"), turn("right"), stop_walking()]`，交给 `run_walk` 统一执行。转弯有前向速度。任务 5 只在空地行走，导航见任务 7，桌下操作见任务 6 和 8。
- `simulation/locomotion.py` 用骨盆 IMU、关节编码器、速度指令与前次动作，在 CPU 上运行官方 G1-29 策略。物理 200 Hz，每 4 步推理一次。先按名称找到 29 个电机，再根据 deploy.yaml 的 joint_ids_map 排列，手指 14 轴不受控。行走时双臂也由策略控制，不能同时运行伸手技能。
- 只在行走场景中按 Unitree URDF 设置足底四球碰撞，默认资产和任务 0–4 保持原样。仅初始化时设置起始关节角，行走中使用驱动目标。未访问仿真世界坐标。无需 VLM、DDS 或联网推理。权重、配置和许可见 [第三方记录](THIRD_PARTY_NOTICES.md)。
- `outputs/walk/result.json` 记录各阶段、骨盆最大倾斜、IMU 偏航和关节反馈。位移来自假设支撑足不滑动的腿部 FK 里程估计，存在滑移和漂移。completed 表示测试方向通过，check_motion 表示某段位移或转角不足，stopped 表示异常中断。制动末 0.2 秒腿关节峰值速度超过 0.8 rad/s 或骨盆倾斜超过 35° 时中断。未验证真机、坡地或复杂场景。

## 13  运行 Unitree 双臂与 Dex3 演示

保持 `DEMO = "agent"`，按 Ctrl + F5，输入 **4**。从外部视角观察双臂前移 6 cm、上抬 10 cm，保持腕部朝向，双手握拳、张开，双臂复位。也可设环境变量 `G1_TASK=4`。无桌面，无模型请求，仅仿真。

- `simulation/unitree_motion.py` 的 `align` 把 29 个身体电机和左右手各 7 个电机按名称映射到本机 43 列。官方身体 15–21 为左臂，22–28 为右臂。手的 0–6 各自编号。运行时不硬编码本机列号。
- 物理初始化后可调用 `UnitreeMotion(robot, simulation_app, SimulationManager.get_physics_dt()).hand("right", 0.5)`。支持 left、right、both，0 张开，1 握拳。角度单位为弧度。仅演示空握，未验证接触与抓取。
- 查看 `outputs/unitree/demo.json` 中的索引、目标角、编码器读数和最大误差。双臂阈值 0.03 rad，双手 0.05 rad。passed 只验证四个阶段末端的关节角。
- [上游来源及许可](THIRD_PARTY_NOTICES.md)。本项目从 Unitree Sim Isaac Lab 复用 IK 及手型，直接驱动 Isaac Sim。原有 0–3 与对话模式使用原视觉流程。官方腕前控制点和原视觉任务的中指关节点不同，不要混用。

## 11  让 G1 根据指令伸手

VS Code 按 Ctrl + F5。先在终端输入任务，再等待 Isaac Sim 打开。一次启动执行一个任务，结束后保持姿势。仅用于仿真。

- **本地技能测试**　回车或输入 `1` 选黄球，`2` 选红方块，`3` 选蓝圆柱，`0` 只观察。此模式不调用模型。
- **VLM 决策**　确认共享时段后，在 Arc Studio 连接 SSH 并启动模型。输入中文指令，如「请把右手伸向那个黄色的球」或「把右手伸向画面最左边的物体」。按提示粘贴「获取 API」中的当前会话密钥，输入隐藏。重连后需使用新密钥。程序默认向本机隧道 `127.0.0.1:18765` 的 `g1-vlm` 发送仿真头部 RGB 图、指令和反馈。结束后在工作台释放模型。
- 自动测试可用环境变量 `G1_TASK` 代替输入。VLM 模式还可从进程环境读取 `G1_VLM_KEY`，请勿将密钥写进代码或启动配置。

### 12  在当前对话里让助手看图决策

按 Ctrl + F5，在终端输入 `@把右手伸向画面最左边的物体`。看到 `CHAT waiting` 后，在有本机文件访问权限的当前对话中说「读取 G1 当前画面，帮我完成这次任务」。也可以直接在对话中让助手启动任务并连续处理两帧。等待时物理仿真暂停，每帧超时 5 分钟。关闭窗口可取消。

`simulation/chat_bridge.py` 只在本机交换文件，不需要 Arc Studio、API Key 或本地推理服务。助手通过对话工具查看帧并回写动作。程序不会主动唤醒聊天或在对话结束后继续生成决策。此模式用于交互实验，日志模式为 `chat`，应与全自动模型结果分开统计。

1. 在项目根目录用 `python -m simulation.chat_bridge` 列出待处理编号，读取对应 `outputs/chat/<编号>/frame.png`、任务和反馈。不要按上一帧的位置猜目标。
2. 由助手按当帧画面运行 `python -m simulation.chat_bridge <编号> reach_object yellow_ball` 等指令。可选目标为 `yellow_ball`、`red_cube`、`blue_cylinder`。也可回复 `observe`、`stop` 或 `done`。不明确或要求未支持动作时选 `stop`。
3. 伸手后查看新编号对应的照片与到位反馈，再选 `done` 或 `stop`。每个编号只使用一次。任务和图片保存在被 Git 忽略的 outputs 目录。需要测试后自动关闭时可设置进程环境变量 `G1_EXIT_AFTER_TASK=1`。

### 从哪里读代码

1. `simulation/agent.py` 的 `run_task` 管理观察、决策、执行和反馈。模型每轮只返回一个 JSON 动作，如 `{"skill":"reach_object","target":"yellow_ball"}`。
2. `simulation/skills.py` 的 `observe` 和 `reach_object` 连接相机与右臂。OpenCV 用当前帧定位，IK 决定关节角，FK 验证悬停。模型无法直接传入坐标或关节角。
3. `simulation/vlm.py` 发送头部照片。模型可以要求再观察一次，伸手后只能确认结束或停止。目标不唯一、缺深度或标记、IK 失败时不伸手。模型不可用时停止，不自动改用本地动作。

`outputs/vision/agent.json` 记录本次模式、步骤与结果。只有 `done` 表示悬停成功且流程完成，`observed` 表示只观察，`stopped` 请检查原因。查看 `detected.png` 和本次调用伸手后生成的 `after_reach.png`。未伸手时请忽略上次的动作图和 `reach.json`。

限静止桌面、右手单次悬停，不支持抓取、移动或动态避障。多目标场景单独摆放三个物体。将 main.py 中的 DEMO 改为 `"visual_reach"` 可重放原红方块实验。用 Python 3.12 在项目根目录运行 `python -m unittest discover -s tests` 可离线测试调度。
