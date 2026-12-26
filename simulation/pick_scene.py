"""L 形路线末端的桌下搁板，场景坐标仅用于搭建。"""
from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, UsdShade
from isaacsim.core.experimental.prims import RigidPrim

EDGE = .078


def build_pick_scene(stage, x, y):
    # x,y 是桌子前缘中央，沿 +Y 走近。右侧是 +X。
    def box(name, center, size, color):
        shape = UsdGeom.Cube.Define(stage, "/World/" + name)
        shape.CreateSizeAttr(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        shape.CreateDisplayColorAttr([color])
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.002)
        return prim

    wood = (.54, .29, .12)
    steel = (.07, .11, .14)
    box("Tabletop", (x,y+.34,.887), (1.45,.68,.044), wood)
    for i, dx in enumerate((-.68,.68)):
        for j, dy in enumerate((.055,.62)):
            box(f"Leg{i}{j}", (x+dx,y+dy,.433), (.052,.052,.866), steel)
    box("Shelf", (x,y+.29,.43), (1.35,.64,.024), (.38,.42,.44))
    cube = box("RedBlock", (x+.22,y+.075,.442+EDGE/2+.003), (EDGE,)*3, (.92,.012,.007))
    UsdPhysics.RigidBodyAPI.Apply(cube)
    UsdPhysics.MassAPI.Apply(cube).CreateMassAttr(.065)
    PhysxSchema.PhysxContactReportAPI.Apply(cube).CreateThresholdAttr(0.0)
    material = UsdShade.Material.Define(stage, "/World/Foam")
    surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    surface.CreateStaticFrictionAttr(1.35)
    surface.CreateDynamicFrictionAttr(1.15)
    surface.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(cube).Bind(material, UsdShade.Tokens.strongerThanDescendants,"physics")
    links = [f"/World/G1/right_hand/right_hand_{finger}_{j}_link"
             for finger in ("thumb","middle","index") for j in ((1,2) if finger=="thumb" else (0,1))]
    return RigidPrim("/World/RedBlock", contact_filter_paths=links+["/World/Shelf"],max_contact_count=64)
