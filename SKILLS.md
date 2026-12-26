# G1 技能调用手册

在 VS Code 里保持 `main.py` 的 `DEMO = "agent"`，按 **Ctrl + F5**。启动提示出现后，每次输入一个编号或一行 JSON。也可把同一行内容放进进程环境变量 `G1_TASK`。本页的编号和 JSON 都在本机执行，无需启动模型。

| 输入 | 在 Isaac Sim 中看到的动作 |
| --- | --- |
| `0` | 用头部相机观察桌面 |
| `1` / `2` / `3` | 右手悬停在黄球、红方块、蓝圆柱附近 |
| `4` | 双臂前移抬高、握拳、松手、复位 |
| `5 前进 左转 前进` | 在空地依次行走，方向相对身体 |
| `6` | 沿固定路线走到桌前，蹲下夹起红方块，保持夹持 |
| `7` | 绕过已知地图中的挡板，到达正前方 2.4 米处的目标附近 |
| `8` | 运行任务 6，接着放回方块、松手、撤臂、起身 |

## 直接粘贴的计划

观察后向红方块伸手。若检测到两个红方块或无法定位，停止本次任务。

```json
{"scene":"desk","actions":[{"skill":"observe"},{"skill":"reach_object","target":"red_cube"}]}
```

双臂向前 6 厘米并抬高 10 厘米，双手半握后张开，再读取关节角。

```json
{"scene":"arms","actions":[{"skill":"move_arms","delta_m":[0.06,0,0.1]},{"skill":"hand","side":"both","closure":0.5},{"skill":"hand","side":"both","closure":0},{"skill":"read_joints"}]}
```

前进 2 秒，左转 1 秒。每段移动后自动收步。

```json
{"scene":"walk","actions":[{"skill":"forward","seconds":2},{"skill":"turn_left","seconds":1}]}
```

绕障到目标点。坐标相对起点，x 朝前，y 朝左，单位为米。

```json
{"scene":"navigation","actions":[{"skill":"navigate","goal_m":[2.4,0]}]}
```

复现任务 8。删除最后四项即可在夹起后结束。

```json
{"scene":"shelf","actions":[{"skill":"forward_1"},{"skill":"turn_left"},{"skill":"forward_2"},{"skill":"look_down"},{"skill":"squat"},{"skill":"approach"},{"skill":"lower"},{"skill":"pinch"},{"skill":"lift"},{"skill":"place"},{"skill":"release"},{"skill":"retreat"},{"skill":"stand_up"}]}
```

早期腕部 IK 教学，可用固定目标练习。这个独立场景使用预设世界坐标，视觉实验和模型不会调用它。

```json
{"scene":"targets","actions":[{"skill":"reach_target","target":"red"}]}
```

## 场景与技能

每次启动只选一个场景。场景决定相机、碰撞体、关节驱动和可用技能。程序启动前检查 JSON 的字段、范围、场景和动作顺序。地图是否连通、目标是否可见、动作能否到位在运行时检查。只有满足结束条件时，计划末尾才能自动补上 `done`。

| 场景 | 技能 | 参数和限制 |
| --- | --- | --- |
| desk | `observe` | 首步必选，最多观察两次。返回检测结果及桌面标记重投影误差 `table_rms_px` |
| desk | `reach_object` | `target` 选 `red_cube`、`yellow_ball`、`blue_cylinder`。一次右手悬停 |
| arms | `read_joints` | 读取身体 29 轴与双手各 7 轴，单位弧度 |
| arms | `elbow`、`raise_hand`、`arm_demo` | 屈肘、抬手、双臂和双手组合演示 |
| arms | `move_arms` | `delta_m` 为双臂共同的三维相对位移，每轴限 ±0.12 米，保持腕部朝向 |
| arms | `hand` | `side` 选 `left`、`right`、`both`。闭合度 `closure` 从 0 到 1，只控制姿态 |
| targets | `reach_target` | `target` 选 `red` 或 `blue` |
| walk | `forward`、`backward`、`left`、`right`、`turn_left`、`turn_right`、`stop_walking` | `seconds` 为 0.5 到 6 秒，可省略。移动默认 2 秒，收步默认 1.5 秒 |
| navigation | `navigate` | 可省略 `goal_m`。x 在 0.3 到 2.4 之间，y 在 −1.5 到 1.5 之间，间距 0.1 米。仅一次导航 |
| shelf | `forward_1` → `turn_left` → `forward_2` | 固定路线，分段检查行走反馈。此处转弯无参数 |
| shelf | `look_down` → `squat` → `approach` → `lower` | 俯视定位，下蹲后更新位置，伸手再降低 |
| shelf | `pinch` → `lift` | 检查指尖接触和抬升保持，成功后可结束或放回 |
| shelf | `place` → `release` → `retreat` → `stand_up` | 检查搁板承重，张手，确认指尖脱离，再撤臂、起身复查 |
| 通用 | `done`、`stop` | 正常结束、停止后续调度。中止不会自动撤臂或回到初始姿势 |

`arms`、`targets`、`walk` 每次最多执行八个动作。行走策略也控制双臂，不能同时接受另一组手臂目标。`stop_walking` 让行走策略收步，之后还可继续走。`stop` 结束本次任务。

## Python 与模型共用的接口

1. [skill_api.py](simulation/skill_api.py) 定义技能名、参数与合法顺序。`parse_task("8")` 可离线查看完整计划。
2. [runtime.py](simulation/runtime.py) 将同一接口连接到当前场景的控制器。桌下任务的相机、行走和抓取状态由 [pickup.py](simulation/pickup.py) 保管。
3. 在仿真主线程获取 `api` 后，用 `api.allowed()` 查询下一步，再调用 `api.dispatch(...)`。执行异常会记录失败、锁定该会话并抛出异常。无效输入在动作执行前被拒绝。

```python
# 已创建 DeskSkills 实例 skills 后
from simulation.runtime import desk_api

api, images = desk_api(skills)
frame = api.dispatch({"skill": "observe"})
print(frame["data"]["objects"], frame["allowed"])
result = api.dispatch({"skill": "reach_object", "target": "red_cube"})
print(result["status"], result["elapsed_s"], result["data"])
api.dispatch({"skill": "done"})
```

模型只能在桌面和桌下场景发出单步指令。桌面输入自然语言，例如“伸手指向黄色的球”。桌下输入 `shelf 走到桌前夹起红方块再放回去`。每轮传入头部图像、任务和反馈，等待时暂停仿真。桌下流程按顺序开放下一步，模型可中止，夹起后可以选择结束或放回。这一版尚未开放任意技能组合给模型。

A100 上的视觉模型服务需支持带图片的 `/v1/chat/completions` 和纯 JSON 动作回复。用 SSH 将服务转发至本机。程序只访问 `127.0.0.1`，通过 `G1_VLM_PORT` 和 `G1_VLM_MODEL` 选择端口与模型名，默认值为 `18765` 和 `g1-vlm`。密钥用隐藏输入或进程变量 `G1_VLM_KEY`。连接异常会中止任务。手动看图用 `@任务`、`6 chat` 或 `8 chat`，具体文件交换方式见 [README](README.md)。

## 怎么判断任务完成了

- **桌面** 使用头部 RGB-D、桌面标记和关节反馈。`error_m` 是手部控制点与估计悬停点的 FK 距离，无法单独证明目标定位准确。
- **导航** 在预先给定的静态平面图上，把障碍区向外扩 0.5 米，用 SciPy 的 Dijkstra 搜索并合并直线路段。支撑足里程计和 IMU 每 20 毫秒更新跟踪指令。终点估计误差超过 0.18 米、中心估计距离障碍小于 0.32 米或超时会中止。滑步会引起漂移，中心距离也无法代表四肢净空。当前不检测未知或移动障碍。
- **桌下** 用头部相机定位方块，不读物体世界位姿。仿真接触力提供额外反馈。要求抬手超过 4 厘米，保持 2 秒期间 20 次采样都有三指接触，搁板卸载。放回时小步下降，确认搁板受力后张手，指尖脱离再撤臂。起身时检查 IMU 姿态并重新定位，前后位置相差超过 5 厘米会中止。只验证固定场景中的 7.8 厘米、65 克方块。任务 8 空手起身，尚未实现负重行走。
- **范围** 任务 7 与任务 8 是两个独立场景。所有动作只用于仿真，尤其是桌下任务快速转向，指令超出官方真机部署范围。

非桌下任务报告保存在 `outputs/skills/<编号>.json`。桌下任务的图像和报告在 `outputs/pickup/<编号>/`，成功夹起为 `lifted`，放回并起身为 `returned`。中止时先看 `reason` 与 `results`。桌面和行走旧版文件也保留。

在项目根目录运行 `python -m simulation.evaluate`，把有逐步记录且已结束的实验导出到 `outputs/skill_runs.csv`，包括中止记录。按场景和模式区分本地计划、人工确认与模型决策。空白指标表示该轮没有相应测量。`action_wall_s` 为已调度动作的实际耗时之和，未计入等待模型或人工确认的时间。实验输出不进入 Git。

离线验证用 `python -m unittest discover -s tests`。完整测试需要 NumPy、SciPy、Pillow、OpenCV 等依赖，可使用本机 Isaac Sim 的 Python 环境。
