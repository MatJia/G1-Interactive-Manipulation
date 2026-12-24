"""G1 头部 RGB-D。D435 安装点固定在躯干上，镜头随机器人运动。"""
from pathlib import Path

import numpy as np
from PIL import Image
import omni.replicator.core as rep
from isaacsim.sensors.experimental.rtx import RtxCamera, SingleViewDepthCameraSensor

from .calibration import BASELINE_M, FOCAL_PX, RESOLUTION, align_depth

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "vision"

HEAD_MOUNT = "/torso_link/d435_link"


def create_camera(robot, stage):
    mount = robot.prim_path + HEAD_MOUNT
    if not stage.GetPrimAtPath(mount).IsValid():
        raise RuntimeError(f"Missing G1 RGB-D mount: {mount}")
    camera = RtxCamera(mount + "/HeadRGBD")
    # 仅设置相对安装姿态。D435 的 +X 朝前，USD 相机的 -Z 朝前、+Y 朝上。
    camera.set_local_poses(translations=[[0, 0, 0]], orientations=[[0.5, 0.5, -0.5, -0.5]])
    h, w = RESOLUTION
    camera.camera.set_focal_lengths(0.00193)
    camera.camera.set_apertures(0.00193 * w / FOCAL_PX, 0.00193 * h / FOCAL_PX)
    camera.camera.set_clipping_ranges(0.025, 12.0)
    sensor = SingleViewDepthCameraSensor(camera, resolution=RESOLUTION,
                                         annotators=["depth_sensor_distance"])
    sensor.set_sensor_baseline(BASELINE_M * 1000)
    sensor.set_sensor_focal_length(FOCAL_PX)
    sensor.set_sensor_size(float(w))
    sensor.set_sensor_maximum_disparity(110.0)
    sensor.set_sensor_distance_cutoffs(minimum_distance=0.25, maximum_distance=6.0)
    sensor.set_sensor_noise_parameters(noise_mean=0.1, noise_sigma=0.2)
    sensor.set_sensor_disparity_confidence(0.99)
    sensor.set_sensor_output_mode(0)
    sensor.set_enabled_post_processing(True)
    color = rep.AnnotatorRegistry.get_annotator("rgb")
    color.attach([str(sensor.render_product.GetPath())])
    print(f"Head camera mounted on {mount}")
    return sensor, color


def capture_frame(pair, app):
    sensor, color = pair
    for _ in range(45):
        app.update()
        rgba = color.get_data()
        distance, _ = sensor.get_data("depth_sensor_distance")
        if distance is None or rgba is None or rgba.ndim != 3:
            continue
        rgb = rgba[..., :3].copy()
        depth = distance.numpy().squeeze().copy()
        if rgb.shape != (*RESOLUTION, 3) or depth.shape != RESOLUTION:
            continue
        valid = np.isfinite(depth) & (depth >= 0.25) & (depth <= 6.0)
        if valid.mean() > 0.15 and rgb.std(axis=(0, 1)).max() > 8:
            return rgb, align_depth(depth)
    raise RuntimeError("G1 head sensor did not return a usable RGB-D frame")


def save_frame(rgb, depth):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(OUTPUT / "rgb.png")
    np.save(OUTPUT / "depth_m.npy", depth)
    # 深度预览仅用于查看。近处亮，远处暗，无效像素为黑色。
    valid = np.isfinite(depth) & (depth > 0)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    preview[valid] = np.clip(255 * (1.25 - depth[valid]) / 0.95, 0, 255)
    Image.fromarray(preview).save(OUTPUT / "depth.png")
    print(f"RGB {rgb.shape} {rgb.dtype}   depth {depth.shape} {depth.dtype}")
    print(f"Registered depth coverage {valid.mean():.1%}")
    print(f"Saved RGB-D to {OUTPUT}")
