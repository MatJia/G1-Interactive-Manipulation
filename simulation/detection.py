"""08. 用 OpenCV 在 G1 相机画面中找出桌上物体。无需读取仿真物体位姿。"""
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .calibration import K, RESOLUTION, backproject, camera_to_pelvis, camera_to_table
else:
    from calibration import K, RESOLUTION, backproject, camera_to_pelvis, camera_to_table

# OpenCV 的 8 位 HSV 中 H 取 0~179，红色跨过首尾边界。
HUE_RANGES = {"red": [(0, 9), (170, 179)], "yellow": [(20, 35)], "blue": [(100, 135)]}
MIN_AREA = 400  # 像素面积，针对当前 848×480 的相机


def color_mask(hsv, ranges):
    """白色像素表示匹配。限制饱和度和亮度，过滤灰色垫子和阴影。"""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, (low, 100, 40), (high, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def classify_shape(contour):
    """只针对当前视角下的球、方块、直立圆柱，用二维轮廓估计形状。"""
    contour = cv2.convexHull(contour)  # 修补指尖遮住的小缺口
    _, _, w, h = cv2.boundingRect(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * np.pi * cv2.contourArea(contour) / perimeter**2
    corners = len(cv2.approxPolyDP(contour, 0.025 * perimeter, True))
    if 0.8 < h / w < 1.2 and circularity > 0.93 and corners >= 7:
        return "ball"
    if 1.35 < h / w < 2.4 and corners >= 6:
        return "cylinder"
    # 边角被指尖局部遮住时，轮廓可能多出一个短边。再用稍大的容差拟合。
    if corners == 7 and circularity < 0.92:
        corners = len(cv2.approxPolyDP(contour, 0.032 * perimeter, True))
    if 0.75 < h / w < 1.35 and 4 <= corners <= 6:
        return "cube"
    return "unknown"


def detect_objects(rgb, depth):
    """输入为相机的 RGB 和对应的米制深度，输出检测列表和前景掩膜。"""
    if rgb.shape[:2] != depth.shape:
        raise ValueError("RGB and depth must have matching dimensions")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    foreground = np.zeros(depth.shape, np.uint8)
    objects = []
    for color, ranges in HUE_RANGES.items():
        mask = color_mask(hsv, ranges)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < MIN_AREA:
                continue
            # 图像矩给出轮廓质心，u 是列，v 是行。NumPy 索引时行在前。
            m = cv2.moments(contour)
            u = round(m["m10"] / m["m00"])
            v = round(m["m01"] / m["m00"])
            # 模拟双目有无效像素。仅对质心附近、同一物体内的有效深度取中位数。
            roi = np.s_[max(v-4, 0):v+5, max(u-4, 0):u+5]
            local = depth[roi]
            samples = local[(mask[roi] > 0) & np.isfinite(local) & (local > 0)]
            valid = mask[v, u] != 0 and samples.size >= 8
            z = float(np.median(samples)) if valid else None
            objects.append(dict(color=color, shape=classify_shape(contour),
                                center_uv=(u, v), bbox_xywh=cv2.boundingRect(contour),
                                depth_m=round(z, 4) if valid else None))
            cv2.drawContours(foreground, [contour], -1, 255, cv2.FILLED)
    objects.sort(key=lambda obj: obj["center_uv"][0])
    return objects, foreground


def localize(rgb, objects, waist_rad):
    """可见表面点。桌面原点为两码中心的中点，骨盆原点随 G1 移动。"""
    if rgb.shape[:2] != RESOLUTION:
        raise ValueError("Use a fresh head camera frame matching the calibration")
    table = camera_to_table(rgb)
    pelvis = camera_to_pelvis(waist_rad) if waist_rad is not None else None
    if table is None:
        print("Table pose unavailable: both tags must be visible and consistent")
    else:
        print(f"Table reprojection RMS: {table[2]:.2f} px")
    for obj in objects:
        z = obj["depth_m"]
        obj["surface_camera_m"] = obj["surface_table_m"] = obj["surface_pelvis_m"] = None
        if z is None:
            continue
        p = backproject(*obj["center_uv"], z)
        obj["surface_camera_m"] = p.round(5).tolist()
        for key, pose in [("surface_table_m", table), ("surface_pelvis_m", pelvis)]:
            if pose is not None:
                obj[key] = (pose[0] @ p + pose[1]).round(5).tolist()
        print(f'{obj["color"]} surface (m) table={obj["surface_table_m"]} pelvis={obj["surface_pelvis_m"]}')
    return table


def run_detection(rgb, depth, output, waist_rad=None, *, return_pose=False):
    objects, mask = detect_objects(rgb, depth)
    table = localize(rgb, objects, waist_rad)
    # 相机给 RGB，OpenCV 保存彩色图用 BGR。
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    label_rects = []
    for obj in objects:
        u, v = obj["center_uv"]
        x, y, w, h = obj["bbox_xywh"]
        label = f'{obj["color"]} {obj["shape"]}'
        z = obj["depth_m"]
        distance = f"{z:.3f} m" if z is not None else "no depth"
        print(f"OpenCV  {label:16s} (u,v)=({u},{v})  depth={distance}")
        white, ink = (255, 255, 255), (35, 29, 23)
        cv2.rectangle(image, (x, y), (x+w-1, y+h-1), white, 1)
        cv2.drawMarker(image, (u, v), ink, cv2.MARKER_CROSS, 15, 4)
        cv2.drawMarker(image, (u, v), white, cv2.MARKER_CROSS, 13, 2)
        left = max(0, min(u-69, image.shape[1]-138))
        # 三个物体靠近时，将相邻标签错开放置。
        top = max(0, y-67)
        while top >= 48 and any(abs(left-l) < 142 and abs(top-t) < 46 for l, t in label_rects):
            top -= 48
        label_rects.append((left, top))
        cv2.rectangle(image, (left, top), (left+137, top+42), ink, -1)
        for i, text in enumerate((label, distance)):
            cv2.putText(image, text, (left+9, top+17+18*i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.49 if i == 0 else 0.43, white, 1, cv2.LINE_AA)

    output.mkdir(parents=True, exist_ok=True)
    frame = dict(K=K.tolist(), waist_yaw_roll_pitch_rad=waist_rad,
                 camera_to_table=None if table is None else dict(
                     R=table[0].tolist(), t_m=table[1].tolist(), rms_px=table[2]))
    (output / "frame.json").write_text(json.dumps(frame, indent=2), encoding="utf-8")
    for name, pixels in [("mask.png", mask), ("detected.png", image)]:
        if not cv2.imwrite(str(output / name), pixels):
            raise OSError(f"Could not save {name}")
    (output / "objects.json").write_text(json.dumps(objects, indent=2), encoding="utf-8")
    print(f"OpenCV  {len(objects)} objects -> {output / 'detected.png'}")
    return (objects, table) if return_pose else objects


if __name__ == "__main__":
    # 离线练习，使用上次采集的文件，只依赖 NumPy 和 OpenCV。
    folder = Path(__file__).resolve().parents[1] / "outputs" / "vision"
    bgr = cv2.imread(str(folder / "rgb.png"))
    if bgr is None or not (folder / "depth_m.npy").exists():
        raise FileNotFoundError("Run the vision demo first to capture RGB and depth")
    info = folder / "frame.json"
    angles = json.loads(info.read_text(encoding="utf-8"))["waist_yaw_roll_pitch_rad"] if info.exists() else None
    run_detection(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.load(folder / "depth_m.npy"), folder, angles)
