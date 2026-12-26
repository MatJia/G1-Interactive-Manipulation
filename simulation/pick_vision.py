"""桌下红色方块，用头部 RGB-D、相机安装几何、IMU 和腿部 FK 求位置。"""
import cv2
import numpy as np

from .calibration import camera_to_pelvis, K


def locate(rgb, depth, q, R, foot, edge, previous=None):
    # 用半径较小的 HSV 红色区域，拒绝多目标和深度不足。
    h, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red = ((h < 8) | (h > 170)) & (sat > 120) & (value > 70)
    contours, _ = cv2.findContours(red.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    targets = [c for c in contours if cv2.contourArea(c) > 450]
    if len(targets) != 1:
        raise ValueError("Expected one visible red block")
    mask = cv2.drawContours(np.zeros_like(h), targets, 0, 1, -1)
    v, u = np.nonzero(red & (mask > 0) & np.isfinite(depth) & (depth > .25) & (depth < 1.2))
    if len(u) < 250:
        raise ValueError("Missing red surface depth")
    A, b = camera_to_pelvis(q[12:15])
    rays = np.stack([u, v, np.ones_like(u)], 1) @ np.linalg.inv(K).T
    cloud = (R @ b - foot) + (rays * depth[v, u, None]) @ (R @ A).T
    top = np.percentile(cloud[:, 2], 92)
    flat = cloud[np.abs(cloud[:, 2] - top) < .008, :2]
    if len(flat) < 100:
        raise ValueError("No reliable block top")
    if previous is None:
        (x, y), size, _ = cv2.minAreaRect(flat.astype(np.float32))
        if not all(.8*edge < d < 1.2*edge for d in size):
            raise ValueError("Unexpected block size")
    else:
        # 下蹲后可能仅看到近侧两面，用已知边长补到中心。
        x = np.percentile(cloud[:, 0], 2) + edge/2
        y = np.percentile(cloud[:, 1], 98) - edge/2
    center = np.array([x, y, top-edge/2])
    if previous is not None and np.linalg.norm(center - previous) > .04:
        raise ValueError("The block moved or tracking was lost")
    if not (.28 < x < .47 and -.31 < y < -.12 and .42 < center[2] < .53):
        raise ValueError("Outside under-desk grasp region")
    return center
