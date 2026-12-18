import mujoco
import numpy as np

from piano_rl.keyboard import FINGER_OFFSETS, KEYS, TIP_RADIUS

HANDS = ("left", "right")
CONTROL_DT = 0.02
RESIDUAL_SCALE = np.tile(np.array([0.010, 0.010, 0.008] + [0.004, 0.004, 0.004] * 5), 2)
VELOCITY_LIMIT = np.tile(np.array([0.5, 0.5, 0.5] + [0.6, 0.6, 0.6] * 5), 2)


def model_xml():
    bodies = []
    actuators = []
    for key in KEYS:
        color = "0.08 0.09 0.12 1" if key.black else "0.92 0.91 0.87 1"
        length = 0.09 if key.black else 0.15
        center_y = 0.10 if key.black else 0.075
        bodies.append(f'''
        <body name="key_{key.pitch}" pos="{key.x} {center_y} {key.height}">
          <joint name="key_{key.pitch}" type="slide" axis="0 0 1"
                 range="{-key.travel} 0" stiffness="80" damping="1.2"/>
          <geom name="key_{key.pitch}" type="box" pos="0 0 -0.006"
                size="{key.width / 2} {length / 2} 0.006" mass="0.04"
                contype="1" conaffinity="2" rgba="{color}"/>
        </body>''')
    axes = ("1 0 0", "0 1 0", "0 0 1")
    for hand in HANDS:
        color = "0.12 0.48 0.85 1" if hand == "left" else "0.93 0.43 0.18 1"
        bodies.append(f'<body name="wrist_{hand}" pos="0 0.06 0.10">')
        for axis, direction, limits in zip("xyz", axes, ((-0.70, 0.70), (-0.07, 0.07), (-0.04, 0.08))):
            name = f"wrist_{hand}_{axis}"
            limit = f"{limits[0]} {limits[1]}"
            bodies.append(f'<joint name="{name}" type="slide" axis="{direction}" range="{limit}" damping="8"/>')
            actuators.append(f'<position name="{name}" joint="{name}" kp="3000" kv="100" ctrlrange="{limit}" forcerange="-150 150"/>')
        bodies.append(f'<geom type="box" size="0.060 0.012 0.008" mass="0.8" contype="0" conaffinity="0" rgba="{color}"/>')
        for finger, offset in enumerate(FINGER_OFFSETS):
            bodies.append(f'<body name="finger_{hand}_{finger}" pos="{offset} 0 0">')
            for axis, direction, limits in zip("xyz", axes, ((-0.09, 0.09), (-0.10, 0.10), (-0.16, 0.04))):
                name = f"finger_{hand}_{finger}_{axis}"
                limit = f"{limits[0]} {limits[1]}"
                bodies.append(f'<joint name="{name}" type="slide" axis="{direction}" range="{limit}" damping="0.5"/>')
                actuators.append(f'<position name="{name}" joint="{name}" kp="1000" kv="10" ctrlrange="{limit}" forcerange="-15 15"/>')
            bodies.append(f'<geom name="tip_{hand}_{finger}" type="sphere" size="{TIP_RADIUS}" mass="0.025" contype="2" conaffinity="3" rgba="{color}"/>')
            bodies.append(f'<site name="tip_{hand}_{finger}" size="0.002"/>')
            bodies.append('</body>')
        bodies.append('</body>')
    return f'''<mujoco model="bimanual_piano_surrogate">
      <compiler angle="radian"/>
      <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
      <default>
        <joint limited="true"/>
        <geom friction="0.8 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"/>
      </default>
      <visual><global offwidth="1280" offheight="720"/></visual>
      <worldbody>
        <light pos="0 -0.3 1.5"/>
        <camera name="piano" pos="0 -0.65 0.65" xyaxes="1 0 0 0 0.7071 0.7071"/>
        <geom type="box" size="0.65 0.11 0.015" pos="0 0.07 -0.04"
              contype="0" conaffinity="0" rgba="0.15 0.17 0.20 1"/>
        {''.join(bodies)}
      </worldbody>
      <actuator>{''.join(actuators)}</actuator>
    </mujoco>'''


class PianoPhysics:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(model_xml())
        self.data = mujoco.MjData(self.model)
        robot_joints = self.model.actuator_trnid[:, 0]
        self.robot_qpos = self.model.jnt_qposadr[robot_joints]
        self.robot_dofs = self.model.jnt_dofadr[robot_joints]
        self.key_joints = np.array([self.model.joint(f"key_{key.pitch}").id for key in KEYS])
        self.key_qpos = self.model.jnt_qposadr[self.key_joints]
        self.key_dofs = self.model.jnt_dofadr[self.key_joints]
        self.key_bodies = np.array([self.model.body(f"key_{key.pitch}").id for key in KEYS])
        self.tip_sites = np.array([self.model.site(f"tip_{hand}_{finger}").id for hand in HANDS for finger in range(5)])
        self.tip_geoms = {self.model.geom(f"tip_{hand}_{finger}").id: index for index, (hand, finger) in enumerate((hand, finger) for hand in HANDS for finger in range(5))}
        self.wrist_bodies = [self.model.body(f"wrist_{hand}").id for hand in HANDS]
        self.limits = self.model.actuator_ctrlrange.copy()
        self.travel = np.array([key.travel for key in KEYS])
        self.original = {name: getattr(self.model, name).copy() for name in (
            "body_pos", "jnt_stiffness", "dof_damping", "geom_friction", "actuator_gainprm", "actuator_biasprm"
        )}
        self.last_target = np.zeros(self.model.nu)
        self.delay = 0
        self.queue = []

    def reset(self, target, rng, randomize):
        for name, values in self.original.items():
            getattr(self.model, name)[:] = values
        self.delay = 0
        if randomize:
            self.model.body_pos[self.key_bodies] += rng.uniform(-0.0015, 0.0015, 3)
            self.model.jnt_stiffness[self.key_joints] *= rng.uniform(0.85, 1.15, len(KEYS))
            self.model.dof_damping[self.key_dofs] *= rng.uniform(0.85, 1.15, len(KEYS))
            self.model.geom_friction[:, 0] *= rng.uniform(0.8, 1.2)
            gain = rng.uniform(0.9, 1.1)
            self.model.actuator_gainprm[:] *= gain
            self.model.actuator_biasprm[:] *= gain
            self.delay = int(rng.integers(0, 3))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.robot_qpos] = target
        self.data.ctrl[:] = target
        self.last_target = target.copy()
        self.queue = [target.copy() for _ in range(self.delay)]
        mujoco.mj_forward(self.model, self.data)

    def step(self, target):
        target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        self.last_target += np.clip(target - self.last_target, -VELOCITY_LIMIT * CONTROL_DT, VELOCITY_LIMIT * CONTROL_DT)
        self.queue.append(self.last_target.copy())
        self.data.ctrl[:] = self.queue.pop(0)
        for _ in range(round(CONTROL_DT / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    @property
    def depth(self):
        return np.clip(-self.data.qpos[self.key_qpos] / self.travel, 0.0, 1.2)

    @property
    def tips(self):
        return self.data.site_xpos[self.tip_sites].copy()

    def contacts(self):
        forces = np.zeros(10)
        collision = False
        force = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first = self.tip_geoms.get(contact.geom1)
            second = self.tip_geoms.get(contact.geom2)
            mujoco.mj_contactForce(self.model, self.data, index, force)
            for tip in (first, second):
                if tip is not None:
                    forces[tip] += np.linalg.norm(force[:3])
            if first is not None and second is not None and force[0] > 0.5:
                collision = True
        return forces, collision
