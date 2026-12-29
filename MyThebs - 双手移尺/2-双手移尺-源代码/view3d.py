"""Render the official mesh at recorded angles. No additional simulation or fabricated paths."""

import sys

import numpy as np

from motion import MODELS, NAMES, ROOT

if (ROOT / "deps").is_dir():
    sys.path.insert(0, str(ROOT / "deps"))
import mujoco as mj


class Scene:
    def __init__(self, w=996, h=864):
        import xml.etree.ElementTree as ET

        doc = ET.parse(MODELS / "AzureLoong.xml").getroot()
        assets = {p.name: p.read_bytes() for p in (MODELS / "meshes").glob("*.STL")}
        # Keep only original visual meshes. Add three-point studio lighting.
        world = doc.find("worldbody")
        for b in world.iter("body"):
            name = b.get("name", "")
            for g in list(b.findall("geom")):
                if g.get("group") != "1":
                    b.remove(g)
                    continue
                color = ".76 .80 .84 1"
                if name.endswith(("arm_r_02", "arm_l_02", "arm_l_06", "arm_r_06", "head_yaw")):
                    color = ".13 .20 .27 1"
                if name.endswith(("arm_l_04", "arm_r_04")):
                    color = ".20 .34 .42 1"
                g.set("rgba", color)
        visual = ET.SubElement(doc, "visual")
        ET.SubElement(visual, "global", offwidth=str(w), offheight=str(h), fovy="32")
        ET.SubElement(visual, "quality", offsamples="2", shadowsize="1024")
        ET.SubElement(
            visual,
            "headlight",
            ambient=".32 .35 .39",
            diffuse=".34 .36 .39",
            specular=".07 .07 .08",
        )
        for pos, dc, shade in [
            ("1.6 -1.8 3", "-.65 .65 -.95", ".52 .49 .44"),
            ("-1 .9 2.4", "1 -.8 -.8", ".33 .53 .60"),
        ]:
            ET.SubElement(
                world,
                "light",
                pos=pos,
                dir=dc,
                directional="true",
                diffuse=shade,
                specular=".19 .19 .17",
            )
        ET.SubElement(
            doc.find("asset"),
            "texture",
            name="studio",
            type="skybox",
            builtin="gradient",
            rgb1=".062 .125 .185",
            rgb2=".026 .058 .098",
            width="512",
            height="3072",
        )
        self.m = m = mj.MjModel.from_xml_string(
            ET.tostring(doc, encoding="unicode"), assets=assets
        )
        self.d = mj.MjData(m)
        self.cam = mj.MjvCamera()
        self.qids = [m.joint(s).qposadr[0] for s in NAMES]
        self.renderer = mj.Renderer(m, width=w, height=h)

    def draw(self, q, p, az=151, el=-15, dist=2.02, aim=(0.14, 0.0, 0.22), target=None):
        c = self.cam
        c.lookat[:] = np.array(aim) + [0.0, 0.0, 1.2]
        c.distance = dist
        c.azimuth = az
        c.elevation = el
        self.d.qpos[self.qids] = q
        mj.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera=c)
        sc = self.renderer.scene

        def add(kind, siz, pos, rgba):
            g = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(
                g,
                kind,
                np.array(siz, dtype=float),
                np.array(pos, dtype=float),
                np.eye(3).ravel(),
                np.array(rgba, dtype=np.float32),
            )
            sc.ngeom += 1
            return g

        def stick(a, b, r, color):
            g = add(mj.mjtGeom.mjGEOM_CAPSULE, [r, r, r], a, color)
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, r, a, b)

        pair = p + [0.0, 0.0, 1.2]
        # The markers are a graphical measuring segment, not a simulated solid.
        blue = [0.21, 0.85, 0.86, 1.0]
        amber = [1.0, 0.59, 0.14, 1.0]
        stick(pair[0], pair[1], 0.005, blue)
        add(mj.mjtGeom.mjGEOM_SPHERE, [0.011] * 3, pair.mean(0), amber)
        for j, tip in enumerate(pair):
            add(mj.mjtGeom.mjGEOM_SPHERE, [0.022] * 3, tip, blue)
        if target is not None:
            path = target.mean(1) + [0.0, 0.0, 1.2]
            for x in path:
                add(mj.mjtGeom.mjGEOM_SPHERE, [0.0034] * 3, x, amber)
        return self.renderer.render()

    def close(self):
        self.renderer.close()
