"""Optional offscreen replay of actual traces on OpenLoong's published meshes.

The dynamics are never rerun in this module. MJCF is used for visualisation
only, including when the positions were reported by Drake.
"""
from pathlib import Path
from hashlib import sha256
from xml.etree import ElementTree as ET
import urllib.request

import numpy as np
import mujoco as mj

from neck import BASE, LINKS, load

# Original model files are fetched only for optional video reproduction.
# OpenLoong-Dyn-Control, Apache-2.0. See project notes for credit.
MESH = {
    "Link_arm_l_01": "1223c84ae8a144fb774e773ae2c762a3df2d1b6a10c089c98c97c1f3c97f3543",
    "Link_arm_l_02": "923e3d4b0f9c1dfd65a8355c072a328c79156c11e961c4848d38d31a64b9e4d1",
    "Link_arm_r_01": "49bf35a9006418ae7a771f1b7077748ae0aa9ebc0de76b8fc501195b157a8c7f",
    "Link_arm_r_02": "0bddc81a6a3ad310da6415495bc83d3be124ec837e308310207b515ca6224efd",
    "Link_head_pitch": "7234c4baf3f88cc394f13b0fea65f5cbc06ea78c33d0e51682bca5382865e8d8",
    "Link_head_yaw": "2590d308e5321a3985216c0880546e6993a8ae66b3104cf2d18914e9c685fabe",
    "base_link": "9ba3d7c2541361cb10086381921c02e5adda16eedc535b09a5ee5d6ae76ee581",
}


def assets(root):
    out = {}
    for name, expected in MESH.items():
        filename = name + ".STL"
        path = Path(root) / filename
        if path.exists():
            blob = path.read_bytes()
        else:
            with urllib.request.urlopen(f"{BASE}/models/meshes/{filename}", timeout=45) as f:
                blob = f.read(8_000_000)
        if sha256(blob).hexdigest() != expected:
            raise ValueError("Unverified mesh " + filename)
        if not path.exists():
            with path.open("xb") as dst:
                dst.write(blob)
        out[filename] = blob
    return out


def scene(root, width, height):
    source = ET.fromstring(load(root).mjcf)
    model = ET.fromstring(f"""
    <mujoco model="Gaze replay">
      <compiler angle="radian"/>
      <visual>
        <global offwidth="{width}" offheight="{height}"/>
        <quality offsamples="4" shadowsize="2048"/>
        <headlight ambient="0.18 0.20 0.25" diffuse="0.25 0.27 0.32" specular="0.2 0.2 0.2"/>
        <map znear=".005" zfar="20"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".026 .075 .116" rgb2=".054 .128 .176" width="256" height="256"/>
        <material name="platinum" rgba=".80 .85 .88 1" specular=".46" shininess=".39"/>
        <material name="shell" rgba=".39 .49 .60 1" specular=".46" shininess=".34"/>
        <material name="carbon" rgba=".11 .16 .21 1" specular=".72" shininess=".5"/>
        <material name="lens" rgba=".11 .92 .79 1" emission=".68"/>
      </asset>
      <worldbody>
        <light pos="1 .7 1.35" dir="-1 -.65 -.75" directional="true" diffuse=".60 .58 .53" specular=".33 .33 .29"/>
        <light pos="-.45 -.73 .87" dir=".45 .73 -.4" directional="true" diffuse=".1 .62 .7" specular=".16 .55 .69" castshadow="false"/>
        <light pos=".5 -.95 .2" dir="-.5 .95 .4" directional="true" diffuse=".21 .25 .4" specular=".18 .19 .4" castshadow="false"/>
      </worldbody>
    </mujoco>""")
    asset, world = model.find("asset"), model.find("worldbody")
    for name in MESH:
        ET.SubElement(asset, "mesh", name=name, file=name + ".STL")

    def add(parent, name, mat, move=False, tilt=None):
        part = source.find(f".//body[@name='{name}']")
        body = ET.SubElement(parent, "body", name=name, pos=part.get("pos") if name != "base_link" else "0 0 0")
        if tilt:
            body.set("axisangle", part.find("joint").get("axis") + " " + str(tilt))
        if move:
            body.append(part.find("joint"))
            body.append(part.find("inertial"))
        ET.SubElement(body, "geom", type="mesh", mesh=name, material=mat, contype="0", conaffinity="0")
        return body

    base = add(world, "base_link", "shell")
    yaw = add(base, LINKS[0], "carbon", True)
    head = add(yaw, LINKS[1], "platinum", True)
    for side in ("r", "l"):
        shoulder = add(base, f"Link_arm_{side}_01", "carbon")
        add(shoulder, f"Link_arm_{side}_02", "shell", tilt=-1.27)
    # An illustrative optical centre, not a claim about camera calibration.
    ET.SubElement(head, "geom", type="cylinder", fromto=".086 .033 .14 .100 .033 .14",
                  size=".015", material="carbon")
    ET.SubElement(head, "geom", type="cylinder", fromto=".100 .033 .14 .103 .033 .14",
                  size=".010", material="lens")
    ET.SubElement(head, "geom", type="capsule", fromto=".103 .033 .14 .35 .033 .14",
                  size=".0013", rgba=".22 .98 .84 .70")
    return mj.MjModel.from_xml_string(ET.tostring(model, "unicode"), assets=assets(root))


class View:
    def __init__(self, root, width=640, height=560):
        self.model = scene(root, width, height)
        self.data = mj.MjData(self.model)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, self.cam)
        self.cam.lookat[:] = [.038, .0, .476]
        self.cam.distance = .653
        self.cam.azimuth = 142.
        self.cam.elevation = -9.
        self.renderer = mj.Renderer(self.model, height, width)

    def frame(self, head, azimuth=142., elevation=-9., distance=.653):
        self.data.qpos[:] = head
        mj.mj_forward(self.model, self.data)
        self.cam.azimuth = azimuth
        self.cam.elevation = elevation
        self.cam.distance = distance
        self.renderer.update_scene(self.data, camera=self.cam)
        return self.renderer.render()

    def close(self):
        self.renderer.close()
