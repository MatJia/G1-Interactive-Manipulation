"""07. 固定 RGB-D 相机，与观察场景用的 Viewport 分开。"""
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor

RESOLUTION = (450, 800)  # 高、宽
OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "vision"


def create_camera():
    # 固定在接近 G1 眼睛的高度，朝桌面中心俯视，不随头部转动。
    eye = (0.12, 0.0, 1.34)
    target = (0.54, 0.0, 0.755)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    q = view.GetInverse().ExtractRotationQuat()
    camera = RtxCamera(
        "/World/DeskCamera", positions=[eye],
        orientations=[[q.GetReal(), *q.GetImaginary()]],
    )
    # 此处按米给出焦距与成像面尺寸，800×450 对应 fx = fy = 550 像素。
    camera.camera.set_focal_lengths(0.0165)
    camera.camera.set_apertures(0.024, 0.0135)
    camera.camera.set_clipping_ranges(0.02, 10.0)
    return CameraSensor(camera, resolution=RESOLUTION,
                        annotators=["rgb", "distance_to_image_plane"])


def capture_frame(sensor, app):
    """等待 RTX 生成有效帧，深度表示沿相机光轴的距离，单位为米。"""
    for _ in range(60):
        app.update()
        color, _ = sensor.get_data("rgb")
        distance, _ = sensor.get_data("distance_to_image_plane")
        if color is None or distance is None:
            continue
        rgb = color.numpy()[..., :3].copy()
        depth = distance.numpy().squeeze().copy()
        if rgb.shape != (*RESOLUTION, 3) or depth.shape != RESOLUTION:
            continue
        valid = np.isfinite(depth) & (depth > 0)
        if valid.mean() > 0.5 and rgb.std(axis=(0, 1)).max() > 8:
            return rgb, depth
    raise RuntimeError("Desk camera did not receive a valid RGB-D frame")


def save_frame(rgb, depth):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(OUTPUT / "rgb.png")
    np.save(OUTPUT / "depth_m.npy", depth)
    # 深度预览仅用于查看。近处亮，远处暗，无效像素为黑色。
    valid = np.isfinite(depth) & (depth > 0)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    preview[valid] = np.clip(255 * (1.25 - depth[valid]) / 0.95, 0, 255)
    Image.fromarray(preview).save(OUTPUT / "depth.png")
    v, u = np.array(depth.shape) // 2
    print(f"RGB {rgb.shape} {rgb.dtype}   depth {depth.shape} {depth.dtype}")
    print(f"Center pixel (u, v)=({u}, {v})  RGB={rgb[v, u]}  depth={depth[v, u]:.3f} m")
    print(f"Saved RGB-D to {OUTPUT}")
