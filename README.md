# G1-Interactive-Manipulation
A contact-aware robotic manipulation project using Unitree G1 in NVIDIA Isaac Sim, exploring inverse kinematics, autonomous button pressing, contact feedback, and failure recovery for agentic humanoid robots.

## 11  让 G1 根据指令伸手

VS Code 按 Ctrl + F5。先在终端输入任务，再等待 Isaac Sim 打开。一次启动执行一个任务，结束后保持姿势。仅用于仿真。

- **本地技能测试**　回车或输入 `1` 选黄球，`2` 选红方块，`3` 选蓝圆柱，`0` 只观察。此模式不调用模型。
- **VLM 决策**　确认共享时段后，在 Arc Studio 连接 SSH 并启动模型。输入中文指令，如「请把右手伸向那个黄色的球」或「把右手伸向画面最左边的物体」。按提示粘贴「获取 API」中的当前会话密钥，输入隐藏。重连后需使用新密钥。程序仅向本机隧道 `127.0.0.1:18765` 的 `g1-vlm` 发送仿真头部 RGB 图、指令和反馈。结束后在工作台释放模型。
- 自动测试可用环境变量 `G1_TASK` 代替输入。VLM 模式还可从进程环境读取 `G1_VLM_KEY`，请勿将密钥写进代码或启动配置。

### 从哪里读代码

1. `simulation/agent.py` 的 `run_task` 管理观察、决策、执行和反馈。模型每轮只返回一个 JSON 动作，如 `{"skill":"reach_object","target":"yellow_ball"}`。
2. `simulation/skills.py` 的 `observe` 和 `reach_object` 连接相机与右臂。OpenCV 用当前帧定位，IK 决定关节角，FK 验证悬停。模型无法直接传入坐标或关节角。
3. `simulation/vlm.py` 发送头部照片。模型可以要求再观察一次，伸手后只能确认结束或停止。目标不唯一、缺深度或标记、IK 失败时不伸手。模型不可用时停止，不自动改用本地动作。

`outputs/vision/agent.json` 记录本次模式、步骤与结果。只有 `done` 表示悬停成功且流程完成，`observed` 表示只观察，`stopped` 请检查原因。查看 `detected.png` 和本次调用伸手后生成的 `after_reach.png`。未伸手时请忽略上次的动作图和 `reach.json`。

限静止桌面、右手单次悬停，不支持抓取、移动或动态避障。多目标场景单独摆放三个物体。将 main.py 中的 DEMO 改为 `"visual_reach"` 可重放原红方块实验。用 Python 3.12 在项目根目录运行 `python -m unittest discover -s tests` 可离线测试调度。
