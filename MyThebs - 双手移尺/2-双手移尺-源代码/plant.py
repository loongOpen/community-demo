"""Independent fixed-torso contact-free experiments: official MJCF vs official URDF."""

import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from motion import DT, MODELS, NAMES, ROOT, TIP, points

if (ROOT / "deps").is_dir():
    sys.path.insert(0, str(ROOT / "deps"))


def reduced_mjcf(native=False):
    root = ET.parse(MODELS / "AzureLoong.xml").getroot()
    for child in list(root):
        if child.tag not in ("option", "worldbody", "compiler"):
            root.remove(child)
    torso = root.find(".//worldbody/body")
    for c in list(torso):
        if (
            c.tag == "body" and c.get("name", "").startswith("Link_arm_")
        ) or c.tag == "inertial":
            continue
        torso.remove(c)
    torso.set("pos", "0 0 0")
    for b in torso.iter("body"):
        for c in list(b):
            if c.tag not in ("inertial", "body", "joint"):
                b.remove(c)
    for j in torso.iter("joint"):
        # URDF does not include reflected rotor inertia or dry friction.
        # Also evaluate the original MJCF values as a separate sensitivity check.
        j.set("damping", "0.1")
        j.set("armature", "0.01" if native else "0")
        j.set("frictionloss", "2" if native else "0")
    if {j.get("name") for j in torso.iter("joint")} != set(NAMES):
        raise ValueError("unexpected MJCF joints")
    return ET.tostring(root, encoding="unicode")


def reduced_urdf():
    root = ET.parse(MODELS / "AzureLoong.urdf").getroot()
    links = {"base_link"} | {"Link_" + s[2:] for s in NAMES}
    for el in list(root):
        if el.tag == "link" and el.get("name") in links:
            for c in list(el):
                if c.tag != "inertial":
                    el.remove(c)
        elif el.tag == "joint" and el.get("name") in NAMES:
            for c in list(el):
                if c.tag == "dynamics":
                    el.remove(c)
        else:
            root.remove(el)
    for q in root.findall("joint"):
        if q.find("parent").get("link") not in links:
            raise ValueError("unexpected arm parent")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class Mj:
    name = "MuJoCo"

    def __init__(self, sub=4, native=False, scale=1.0):
        import mujoco as mj

        self.mj = mj
        self.sub = sub
        self.m = m = mj.MjModel.from_xml_string(reduced_mjcf(native))
        m.opt.timestep = DT / sub
        if native:
            self.name = "MuJoCo-native-joints"
        for s in "rl":
            i = m.body("Link_arm_" + s + "_07").id
            m.body_mass[i] *= scale
            m.body_inertia[i] *= scale
        self.d = mj.MjData(m)
        mj.mj_setConst(m, self.d)
        if not (m.nv == m.nq == 14 and [m.joint(i).name for i in range(14)] == NAMES):
            raise ValueError("unexpected DOF order")
        self.idx = [m.body("Link_arm_" + s + "_07").id for s in "rl"]

    def reset(self, q):
        self.mj.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q
        self.mj.mj_forward(self.m, self.d)
        return self.d.qpos, self.d.qvel

    def tips(self):
        self.mj.mj_forward(self.m, self.d)
        return np.array(
            [self.d.xpos[j] + self.d.xmat[j].reshape(3, 3) @ v for j, v in zip(self.idx, TIP)]
        )

    def step(self, tau):
        self.d.qfrc_applied[:] = tau
        self.mj.mj_step(self.m, self.d, nstep=self.sub)
        return self.d.qpos, self.d.qvel

    def close(self):
        pass


class Bullet:
    name = "PyBullet"

    def __init__(self, sub=4, scale=1.0):
        import pybullet as b

        self.b = b
        self.sub = sub
        self.cid = c = b.connect(b.DIRECT)
        b.setGravity(0, 0, -9.81, physicsClientId=c)
        b.setPhysicsEngineParameter(fixedTimeStep=DT / sub, numSubSteps=0, physicsClientId=c)
        f = Path(tempfile.mkdtemp(prefix="ilc_", dir=".")) / "two-arms.urdf"
        f.write_bytes(reduced_urdf())
        try:
            self.uid = u = b.loadURDF(
                os.path.relpath(f),
                useFixedBase=True,
                flags=b.URDF_USE_INERTIA_FROM_FILE,
                physicsClientId=c,
            )
        finally:
            f.unlink()
            f.parent.rmdir()
        lookup = {
            b.getJointInfo(u, j, physicsClientId=c)[1].decode(): j
            for j in range(b.getNumJoints(u, physicsClientId=c))
        }
        self.ids = [lookup[n] for n in NAMES]
        self.ends = [self.ids[6], self.ids[-1]]
        for j in self.ids:
            b.changeDynamics(
                u, j, linearDamping=0, angularDamping=0, jointDamping=0, physicsClientId=c
            )
        for j in self.ends:
            info = b.getDynamicsInfo(u, j, physicsClientId=c)
            if scale != 1.0:
                b.changeDynamics(
                    u,
                    j,
                    mass=info[0] * scale,
                    localInertiaDiagonal=np.array(info[2]) * scale,
                    physicsClientId=c,
                )
        b.setJointMotorControlArray(
            u, self.ids, b.VELOCITY_CONTROL, forces=[0.0] * 14, physicsClientId=c
        )

    def state(self):
        s = self.b.getJointStates(self.uid, self.ids, physicsClientId=self.cid)
        self.qd = np.array([r[1] for r in s])
        return np.array([r[0] for r in s]), self.qd

    def reset(self, q):
        for j, v in zip(self.ids, q):
            self.b.resetJointState(self.uid, j, float(v), 0.0, physicsClientId=self.cid)
        return self.state()

    def tips(self):
        b = self.b

        def tip(j, v):
            x = b.getLinkState(
                self.uid, j, computeForwardKinematics=True, physicsClientId=self.cid
            )
            return (
                np.array(x[4]) + np.asarray(b.getMatrixFromQuaternion(x[5])).reshape(3, 3) @ v
            )

        return np.array([tip(j, v) for j, v in zip(self.ends, TIP)])

    def step(self, tau):
        b = self.b
        u = self.uid
        ids = self.ids
        c = self.cid
        for _ in range(self.sub):
            # Apply the MJCF 0.1 N m s/rad damping explicitly; no default link drag.
            b.setJointMotorControlArray(
                u,
                ids,
                b.TORQUE_CONTROL,
                forces=(tau - 0.1 * self.qd).tolist(),
                physicsClientId=c,
            )
            b.stepSimulation(physicsClientId=c)
            self.qd = np.array([s[1] for s in b.getJointStates(u, ids, physicsClientId=c)])
        return self.state()

    def close(self):
        self.b.disconnect(physicsClientId=self.cid)


if __name__ == "__main__":
    from motion import reference

    t, q, _, _ = reference()
    for p in [Mj(), Bullet()]:
        diff = []
        for i in range(0, len(t), 120):
            p.reset(q[i])
            diff.append(abs(p.tips() - points(q[i : i + 1])[0]).max())
        p.reset(q[0])
        print(
            p.name,
            "tip coordinate worst (mm)",
            max(diff) * 1000,
            "1 ms drop (urad)",
            np.round((p.step(np.zeros(14))[0] - q[0]) * 1e6, 1),
        )
        p.close()
