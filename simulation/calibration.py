"""09. 只使用 RGB、深度、固定标定参数和腰关节编码器。此模块不依赖 Isaac。"""
import cv2
import numpy as np

RESOLUTION = (480, 848)  # height, width
FOCAL_PX = 447.0
BASELINE_M = 0.050
TAG_SIZE = 0.096  # 黑色外框边长，米
TAG_CENTERS = {17: 0.33, 23: -0.33}  # 双码板中心为原点，向前 +X，向左 +Y
H, W = RESOLUTION
K = np.array([[FOCAL_PX, 0, (W-1)/2], [0, FOCAL_PX, (H-1)/2], [0, 0, 1.0]])


def align_depth(raw):
    """将单视点双目模型输出的另一目深度投回 RGB。近处优先，空洞保留 NaN。"""
    v, u = np.nonzero(np.isfinite(raw) & (raw >= 0.25) & (raw <= 6.0))
    z = raw[v, u]
    u_rgb = np.rint(u - FOCAL_PX * BASELINE_M / z).astype(int)
    inside = (u_rgb >= 0) & (u_rgb < raw.shape[1])
    result = np.full(raw.shape, np.inf, np.float32)
    np.minimum.at(result, (v[inside], u_rgb[inside]), z[inside])
    result[~np.isfinite(result)] = np.nan
    return result


def camera_to_table(rgb):
    """从两个已知尺寸和间距的印刷码估计相机相对桌面的外参。"""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return None
    observed = dict(zip(ids.ravel(), corners))
    s = TAG_SIZE / 2
    points, pixels = [], []
    for tag_id, y in TAG_CENTERS.items():
        if tag_id not in observed:
            return None
        points.extend([(s, y+s, 0), (s, y-s, 0), (-s, y-s, 0), (-s, y+s, 0)])
        pixels.extend(observed[tag_id][0])
    points = np.array(points, np.float64)
    pixels = np.array(pixels, np.float64)
    ok, rvec, tvec = cv2.solvePnP(points, pixels, K, None)
    if not ok:
        return None
    predicted = cv2.projectPoints(points, rvec, tvec, K, None)[0].reshape(-1, 2)
    rms = np.sqrt(np.mean(np.sum((predicted - pixels)**2, axis=1)))
    # solvePnP 的输出是 桌面 -> 相机，取逆得到 相机 -> 桌面。
    R = cv2.Rodrigues(rvec)[0].T
    t = -R @ tvec.ravel()
    if not (rms < 1.5 and t[2] > 0 and R[2, 2] < 0):
        return None
    return R, t, float(rms)


def torso_to_pelvis(waist_rad):
    """由三个腰关节的编码器角度计算躯干相对骨盆的旋转和平移。"""
    # https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_mode_15.urdf
    # 当前模型的轴序 Z、X、Y，d435_link 的原点近似为对齐后的光心。
    yaw, roll, pitch = waist_rad
    rz = cv2.Rodrigues(np.array([0., 0., yaw]))[0]
    rx = cv2.Rodrigues(np.array([roll, 0., 0.]))[0]
    ry = cv2.Rodrigues(np.array([0., pitch, 0.]))[0]
    return rz @ rx @ ry, rz @ [-0.0039635, 0., 0.044]


def camera_to_pelvis(waist_rad):
    """用腰关节编码器和标称安装几何估计相机在骨盆系中的位姿。"""
    torso, origin = torso_to_pelvis(waist_rad)
    offset = origin + torso @ [0.0576235, 0.01753, 0.42987]
    mount = cv2.Rodrigues(np.array([0., 0.8307767239493009, 0.]))[0]
    optical = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    return torso @ mount @ optical, offset


def backproject(u, v, z):
    """相机光学系。+X 向右，+Y 向下，+Z 向前。"""
    return np.array([(u - K[0, 2]) * z / FOCAL_PX, (v - K[1, 2]) * z / FOCAL_PX, z])
