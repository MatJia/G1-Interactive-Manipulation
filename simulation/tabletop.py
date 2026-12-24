"""07. 桌面场景。长度单位为米，质量单位为千克。"""
from pxr import Gf, UsdGeom, UsdPhysics

TABLE_Z = 0.75
MAT_Z = TABLE_Z + 0.005
RED_XY = (0.55, -0.14)


def build_tabletop(stage, *, skill_demo=False):
    """桌面和桌腿固定，三个物体从垫子上方 3 cm 处落下。"""
    root = "/World/Desk"
    UsdGeom.Xform.Define(stage, root)

    def box(name, center, size, color, collision=True):
        shape = UsdGeom.Cube.Define(stage, f"{root}/{name}")
        shape.CreateSizeAttr(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        shape.CreateDisplayColorAttr([color])
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

    steel = (0.055, 0.075, 0.09)
    oak = (0.64, 0.39, 0.19)
    box("Top", (0.61, 0, TABLE_Z - 0.02), (0.80, 1.20, 0.04), oak)
    box("Mat", (0.57, 0, TABLE_Z + 0.0025), (0.56, 0.86, 0.005), (0.25, 0.32, 0.34))
    for i, x in enumerate((0.27, 0.95)):
        for j, y in enumerate((-0.54, 0.54)):
            box(f"Leg{i}{j}", (x, y, 0.355), (0.045, 0.045, 0.71), steel)
        box(f"Rail{i}", (x, 0, 0.68), (0.035, 1.03, 0.06), steel)

    # 地面碰撞由原有 GroundPlane 提供。以下三块只用于房间外观。
    box("Floor", (0, 0, -0.009), (8, 8, 0.02), (0.31, 0.33, 0.35), False)
    box("Wall", (-1.35, 0, 1.5), (0.05, 8, 3), (0.72, 0.73, 0.72), False)
    box("Side", (0, 2.1, 1.5), (8, 0.05, 3), (0.55, 0.62, 0.65), False)

    cube = UsdGeom.Cube.Define(stage, f"{root}/RedCube")
    cube.CreateSizeAttr(0.08)
    cylinder = UsdGeom.Cylinder.Define(stage, f"{root}/BlueCylinder")
    cylinder.CreateRadiusAttr(0.045)
    cylinder.CreateHeightAttr(0.14)
    cylinder.CreateAxisAttr("Z")
    ball = UsdGeom.Sphere.Define(stage, f"{root}/YellowBall")
    ball.CreateRadiusAttr(0.045)

    add_reference_print(stage)
    # 多目标实验把三件物体放到右手可及的桌面区域。位置仅用于搭建场景。
    red, blue, yellow = RED_XY, (0.64, 0.01), (0.57, 0.20)
    if skill_demo:
        red, blue, yellow = (0.47, -0.255), (0.485, 0.045), (0.535, -0.085)
    for shape, xy, half_height, color, mass in [
        (cube, red, 0.04, (0.84, 0.035, 0.02), 0.16),
        (cylinder, blue, 0.07, (0.015, 0.16, 0.84), 0.22),
        (ball, yellow, 0.045, (1.0, 0.60, 0.018), 0.09),
    ]:
        shape.AddTranslateOp().Set(Gf.Vec3d(*xy, MAT_Z + half_height + 0.03))
        shape.CreateDisplayColorAttr([color])
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def add_reference_print(stage):
    """在垫子两侧印上 ArUco 码。只改变外观，不给检测器传递世界位置。"""
    import cv2
    from .calibration import TAG_CENTERS, TAG_SIZE

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cell = TAG_SIZE / 6
    for tag_id, lateral in TAG_CENTERS.items():
        # 6×6 个黑白格子，外加一圈白边。网格的上方对应桌面 +X。
        pixels = cv2.aruco.generateImageMarker(dictionary, tag_id, 6)
        mesh = UsdGeom.Mesh.Define(stage, f"/World/Desk/Tag{tag_id}")
        points, colors = [], []
        for i in range(-1, 7):
            for j in range(-1, 7):
                x, y = (3-i)*cell, (3-j)*cell
                points.extend([(x,y,0), (x-cell,y,0), (x-cell,y-cell,0), (x,y-cell,0)])
                black = 0 <= i < 6 and 0 <= j < 6 and pixels[i, j] == 0
                colors.append((0.003,)*3 if black else (0.96,)*3)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * len(colors))
        mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
        mesh.CreateSubdivisionSchemeAttr("none")
        display = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
        display.Set(colors)
        mesh.AddTranslateOp().Set(Gf.Vec3d(0.67, lateral, MAT_Z + 0.0003))
