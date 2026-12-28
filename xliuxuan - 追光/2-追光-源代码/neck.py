"""Two independently parsed OpenLoong neck models and a link-side PVT servo.

Only the model data below is fetched. No repository code is imported or executed.
The local files are used byte-for-byte (read raw, not with newline conversion).
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import pi
from pathlib import Path
import urllib.request
from xml.etree import ElementTree as ET
import json

import numpy as np

COMMIT = "4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e"
BASE = f"https://raw.githubusercontent.com/loongOpen/OpenLoong-Dyn-Control/{COMMIT}"
FILES = {
    "models/AzureLoong.xml": "6bdfef45affea906f84f87ed1f4ecfa8b970c2c28521c85f1dba70b1511e8da7",
    "models/AzureLoong.urdf": "c167a06bcab11953b565696948c7b7a37426e9f211be90e04039bf05e98f4400",
    "common/joint_ctrl_config.json": "800f1b5c8f0c20bbd91f76521894afa3a5f555a42c6fc738875ce33232e84109",
}
JOINTS = ("J_head_yaw", "J_head_pitch")
LINKS = ("Link_head_yaw", "Link_head_pitch")


def verified(path, data):
    if sha256(data).hexdigest() != FILES[path]:
        raise ValueError(f"SHA256 mismatch in {path}. Check the upstream revision and CRLF.")
    return data


def prepare(root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    for path in FILES:
        dest = root / Path(path).name
        if not dest.exists():
            with urllib.request.urlopen(f"{BASE}/{path}", timeout=30) as res:
                data = verified(path, res.read(150_000))
            with dest.open("xb") as out:
                out.write(data)
        verified(path, dest.read_bytes())
        print("Verified", dest)


@dataclass
class Spec:
    mjcf: bytes
    urdf: bytes
    kp: np.ndarray
    kd: np.ndarray
    gear: np.ndarray
    cutoff: np.ndarray
    stops: np.ndarray
    cap: np.ndarray
    reflected: np.ndarray
    max_speed: np.ndarray


@lru_cache
def load(root):
    """Choose the intersection of config, MJCF and URDF for each stop and cap."""
    data = [verified(p, (Path(root) / Path(p).name).read_bytes()) for p in FILES]
    mj, ur = (ET.fromstring(blob) for blob in data[:2])
    cfg = json.loads(data[2])

    def get(key):
        return np.array([cfg[name][key] for name in JOINTS], float)

    stops, caps, rotors = [], [], []
    for name in JOINTS:
        j = mj.find(f".//joint[@name='{name}']")
        m = mj.find(f"./actuator/motor[@joint='{name}']")
        u = ur.find(f"joint[@name='{name}']")
        limit = u.find("limit")
        row = cfg[name]
        if float(m.get("gear")) != row["gear"] or not np.allclose(
            np.fromstring(j.get("axis"), sep=" "), np.fromstring(u.find("axis").get("xyz"), sep=" ")
        ):
            raise ValueError(f"Unexpected axis or gearing for {name}")
        stops.append(min(abs(v) for v in (
            row["minPos"], row["maxPos"], float(limit.get("lower")), float(limit.get("upper")),
            *map(float, j.get("range").split())
        )))
        caps.append(min(row["maxTorque"], float(limit.get("effort")),
                        *(abs(float(v)) * row["gear"] for v in m.get("ctrlrange").split())))
        rotors.append(float(j.get("armature")))
    return Spec(*data[:2], get("kp"), get("kd"), get("gear"), get("PVT_LPF_Fc"),
                np.array(stops), np.array(caps), np.array(rotors), get("maxSpeed"))


class Servo:
    """OpenLoong PVT ordering, with a reference slew limit and zero velocity target."""

    def __init__(self, spec, dt):
        self.s = spec
        self.alpha = dt / (dt + 1.0 / (2 * pi * spec.cutoff))
        self.slew = np.minimum(spec.max_speed, np.radians([154., 105.])) * dt
        self.soft = spec.stops - np.radians(5.)
        self.reference = np.zeros(2)
        self.low = None
        self.saturations = 0

    def step(self, command, position, velocity):
        delta = np.clip(command, -self.soft, self.soft) - self.reference
        self.reference += np.clip(delta, -self.slew, self.slew)
        raw = self.s.kp * (self.reference - position) - self.s.kd * velocity
        self.low = raw if self.low is None else self.low + self.alpha * (raw - self.low)
        if (np.abs(self.low) > self.s.cap).any():
            self.saturations += 1
        return np.clip(self.low, -self.s.cap, self.s.cap)


class MuJoCo:
    """Keep the original joint defaults, including 2 N m dry friction and damping."""

    def __init__(self, spec, dt=.001):
        import mujoco as mj

        self.lib, self.gear = mj, spec.gear
        orig = ET.fromstring(spec.mjcf)
        scene = ET.Element("mujoco", model="AzureNeck")
        ET.SubElement(scene, "compiler", angle="radian")
        option = orig.find("option")
        option.set("timestep", str(dt))
        scene.append(option)
        ET.SubElement(scene, "default").append(orig.find("default/joint"))
        neck = orig.find(f".//body[@name='{LINKS[0]}']")
        for part in neck.iter("body"):
            for geom in part.findall("geom"):
                part.remove(geom)
        ET.SubElement(scene, "worldbody").append(neck)
        actuators = ET.SubElement(scene, "actuator")
        for name in JOINTS:
            actuators.append(orig.find(f"./actuator/motor[@joint='{name}']"))
        self.model = mj.MjModel.from_xml_string(ET.tostring(scene, "unicode"))
        if tuple(self.model.joint(i).name for i in range(self.model.njnt)) != JOINTS:
            raise ValueError("MJCF joint order")
        self.data = mj.MjData(self.model)
        self.reset()

    def reset(self):
        self.lib.mj_resetData(self.model, self.data)

    def state(self):
        return self.data.qpos, self.data.qvel

    def step(self, tau):
        self.data.ctrl[:] = tau / self.gear
        self.lib.mj_step(self.model, self.data)


class Drake:
    """Independent URDF inertias/dynamics, link torques and a discrete Drake plant.

    The upstream URDF omits dry friction. This engine deliberately does not
    import the MJCF's friction law. Optional load scales head mass and inertia.
    """

    def __init__(self, spec, dt=.001, load_factor=1.0):
        from pydrake.multibody.plant import MultibodyPlant
        from pydrake.multibody.parsing import Parser
        from pydrake.systems.analysis import Simulator

        orig = ET.fromstring(spec.urdf)
        robot = ET.Element("robot", name="AzureNeck")
        ET.SubElement(robot, "link", name="base_link")
        for link, joint in zip(LINKS, JOINTS):
            inertial = orig.find(f"link[@name='{link}']/inertial")
            if link == LINKS[1]:
                for elem in (inertial.find("mass"), inertial.find("inertia")):
                    for key, value in elem.items():
                        elem.set(key, str(float(value) * load_factor))
            ET.SubElement(robot, "link", name=link).append(inertial)
            j = orig.find(f"joint[@name='{joint}']")
            if j.find("dynamics") is None:
                ET.SubElement(j, "dynamics", damping="0.1")
            robot.append(j)
        p = self.plant = MultibodyPlant(time_step=dt)
        Parser(p).AddModelsFromString(ET.tostring(robot, "unicode"), "urdf")
        p.WeldFrames(p.world_frame(), p.GetFrameByName("base_link"))
        for name, rotor in zip(JOINTS, spec.reflected):
            act = p.AddJointActuator("drive_" + name, p.GetJointByName(name))
            act.set_default_rotor_inertia(rotor)
        p.Finalize()
        if tuple(p.GetJointByName(n).position_start() for n in JOINTS) != (0, 1):
            raise ValueError("Drake joint order")
        self.dt, self.sim = dt, Simulator(p)
        self.port = p.get_actuation_input_port()
        self.reset()

    def reset(self):
        self.ctx = self.sim.get_mutable_context()
        self.ctx.SetTime(0.)
        self.plant.SetPositionsAndVelocities(self.ctx, np.zeros(4))
        self.u = self.port.FixValue(self.ctx, np.zeros(2))
        self.sim.Initialize()
        self.tick = 0

    def state(self):
        x = self.plant.GetPositionsAndVelocities(self.ctx)
        return x[:2], x[2:]

    def step(self, tau):
        self.u.GetMutableData().get_mutable_value().SetFromVector(tau)
        self.tick += 1
        self.sim.AdvanceTo(self.tick * self.dt)
