"""已知平面图导航。输入坐标相对出生点，x 向前、y 向左，单位米。"""
import math

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# 场景和规划器共享静态平面图，不读取机器人或障碍物的仿真位姿。
BOX = (1.05, 1.35, -.60, .20)
GOAL = (2.4, 0.)
CELL = .1
CLEARANCE = .5


def path_on_grid(occupied, start, goal, margin=0):
    """在膨胀后的占据栅格中做四邻域搜索。无路时禁止起步。"""
    grid = np.asarray(occupied, dtype=bool)
    if grid.ndim != 2 or not grid.size or not isinstance(margin, int) or margin < 0:
        raise ValueError("Invalid grid or clearance")
    blocked = maximum_filter(grid, size=2*margin+1, mode="constant", cval=1)
    for p in (start, goal):
        if len(p) != 2 or any(not 0 <= x < n for x, n in zip(p, grid.shape)) or blocked[tuple(p)]:
            raise ValueError("Start or goal outside free space")
    index = np.arange(grid.size).reshape(grid.shape)
    edges = []
    for axis in (0, 1):
        ids, mask = index.swapaxes(axis, 0), blocked.swapaxes(axis, 0)
        both = ~(mask[:-1] | mask[1:])
        edges.append((ids[:-1][both], ids[1:][both]))
    a, b = (np.concatenate(v) for v in zip(*edges))
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(grid.size, grid.size))
    src, dst = index[tuple(start)], index[tuple(goal)]
    dist, prev = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
    if not np.isfinite(dist[dst]):
        raise ValueError("No route")
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    # 可见直线段合并。线段包围盒必须全空，防止切进障碍角。
    cells = np.array(np.unravel_index(path[::-1], grid.shape)).T
    points = [cells[0]]
    i = 0
    while i < len(cells)-1:
        for j in range(len(cells)-1, i, -1):
            x, y = np.minimum(cells[i], cells[j])
            u, v = np.maximum(cells[i], cells[j])
            if not blocked[x:u+1, y:v+1].any():
                points.append(cells[j])
                i = j
                break
    return np.asarray(points)


def route_to(goal=GOAL):
    ticks = np.arange(-30, 31)
    x, y = np.meshgrid(ticks*CELL, ticks*CELL, indexing="ij")
    a, b, c, d = BOX
    wall = (x >= a-CELL/2) & (x <= b+CELL/2) & (y >= c-CELL/2) & (y <= d+CELL/2)
    end = np.rint(np.array(goal)/CELL).astype(int)+30
    path = path_on_grid(wall, (30, 30), end, round(CLEARANCE/CELL))
    return np.round((path-30)*CELL, 3)


def clearance(position):
    a, b, c, d = BOX
    x, y = position
    return math.hypot(max(a-x, 0., x-b), max(c-y, 0., y-d))


def build_course(stage, goal=GOAL):
    from pxr import Gf, UsdGeom, UsdPhysics
    a, b, c, d = BOX
    for name, xyz, size, color in (
        ("Barrier", ((a+b)/2, (c+d)/2, .43), (b-a, d-c, .86), (.75, .18, .035)),
        ("Destination", (*goal, .003), (.28, .28, .002), (.04, .84, .33)),
    ):
        box = UsdGeom.Cube.Define(stage, "/World/" + name)
        box.CreateSizeAttr(1.)
        box.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        box.CreateDisplayColorAttr([color])
        if name == "Barrier":
            UsdPhysics.CollisionAPI.Apply(box.GetPrim())


def navigate(robot, imu, app, goal_m=GOAL):
    from .locomotion import Walker, drive_until

    path = route_to(goal_m)
    if len(path) < 2:
        raise ValueError("Destination is start")

    class Follower(Walker):
        """每 20 ms 用支撑足里程和 IMU 更新速度，接近路点时减速。"""
        def __init__(self):
            super().__init__(robot, imu, [])
            self.stages += [("navigate", "track", 1350), ("brake", "stop", 1425)]
            self.index = 1
            self.origin = np.zeros(2)
            self.yaw = 0.
            self.speed = np.zeros(3)
            self.trace = []
            self.minimum = float("inf")

        def command_velocity(self, command, frame, remaining):
            if command != "track":
                return super().command_velocity(command, frame, remaining)
            if remaining == 1:  # Walker 已锁定本帧结束条件，最后一帧不再移动制动时刻。
                return np.zeros(3)
            delta = path[self.index] - self.origin - self.xy
            if np.linalg.norm(delta) < .09 and self.index < len(path)-1:
                self.index += 1
                delta = path[self.index] - self.origin - self.xy
            if self.index == len(path)-1 and np.linalg.norm(delta) < .085:
                self.stages[1:] = [("navigate", "track", self.frame+2),
                                   ("brake", "stop", self.frame+77)]
                return np.zeros(3)
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            local = np.array([[c, s], [-s, c]]) @ delta
            cmd = np.clip([1.55*local[0], 1.55*local[1], -1.2*self.yaw],
                          [-.24, -.29, -.2], [.48, .29, .2])
            self.speed += np.clip(cmd-self.speed, -.035, .035)
            return self.speed

        def measure(self, name, R, legs, rates, end):
            # Walker 每段最后一帧会清空 xy，在清零前累计该段。
            start_yaw = self.yaw0
            super().measure(name, R, legs, rates, end)
            self.yaw = math.atan2(R[1, 0], R[0, 0])
            if end:
                p = self.report["phases"][-1]
                c, s = math.cos(start_yaw), math.sin(start_yaw)
                self.origin += np.array([[c, -s], [s, c]]) @ [p["estimated_forward_m"], p["estimated_left_m"]]
            pos = self.origin + self.xy
            self.minimum = min(self.minimum, clearance(pos))
            if self.frame % 10 == 0 or end:
                self.trace.append(pos.round(4).tolist())
            if self.frame > 1425:
                raise RuntimeError('Navigation timed out')
            if self.minimum < .32 or np.max(np.abs(pos)) > 2.85:
                raise RuntimeError("Navigation clearance violated")

    follower = Follower()
    print("NAV path", path, flush=True)
    drive_until(follower, app, len(follower.stages))
    error = float(np.linalg.norm(follower.origin-path[-1]))
    print("NAV error", error, "min clearance", follower.minimum, "end", follower.origin, flush=True)
    if error > .18 or follower.index != len(path)-1:
        raise RuntimeError(f"Goal not reached ({error:.3f} m)")
    return dict(path_m=path.tolist(), estimated_trace_m=follower.trace, goal_error_m=error,
                estimated_clearance_m=follower.minimum, phases=follower.report["phases"])
