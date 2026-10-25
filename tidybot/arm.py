"""Panda arm kinematics and trajectories for the droids scene.

The IK is a port of the Triton Droids onboarding planner (~/Desktop/simulation/task2/ik_planner.py):
damped least squares on MuJoCo's own Jacobians, solving for the TCP (the point between the finger pads,
0.1034 m along the hand's z axis) and the hand orientation. It runs on a private MjData, so planning
never disturbs the simulation state.

Hand frame (body "hand"): z points out of the palm toward the fingertips, the fingers slide along y.
"Gripper yaw" psi means the hand's x axis points along (cos psi, sin psi) in the table plane, so the
fingers close across that direction: for a long object, gripper yaw = the object's yaw.
"""
import mujoco
import numpy as np

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
TCP_OFFSET = 0.1034  # hand origin -> panda_hand_tcp along hand z (from panda.urdf)

HOME_Q = np.array([0.0, 0.392699, 0.0, -1.9635, 0.0, 2.35619, 0.785398])  # onboarding keyframe
# Folded up and leaning back over the base, so neither the overhead camera's view of the desk nor
# the containers is blocked between steps.
PARK_Q = np.array([0.0, -0.8, 0.0, -2.0, 0.0, 0.7, 0.785398])

TOP_SEEDS = (HOME_Q, (0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.785), (0.0, 0.6, 0.0, -1.6, 0.0, 2.2, 0.785))
SIDE_SEEDS = ((0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.785), (0.0, 0.3, 0.0, -2.2, 0.0, 0.9, 0.785),
              (0.0, 0.5, 0.0, -1.8, 0.0, 0.8, -0.785), (0.0, 0.2, 0.0, -2.4, 0.0, 1.2, 2.35))

# Speed profiles: Cartesian speed (m/s) and joint speed (rad/s) caps, minimum duration (s), and the
# time-scaling curve. "min_jerk" starts and stops with zero acceleration; "trapezoid" cruises at
# constant speed between short, hard ramps, which is what makes fast moves slosh liquids.
SPEEDS = {
    "slow":   {"v": 0.10, "w": 0.45, "t_min": 1.6, "profile": "min_jerk"},
    "normal": {"v": 0.40, "w": 1.60, "t_min": 0.5, "profile": "min_jerk"},
    "fast":   {"v": 0.90, "w": 3.00, "t_min": 0.30, "profile": "trapezoid"},
}


def time_scaling(n, profile):
    """n samples of s(t) on (0, 1], ending at 1."""
    tau = np.linspace(0.0, 1.0, n + 1)[1:]
    if profile == "cubic":
        return 3 * tau**2 - 2 * tau**3
    if profile == "trapezoid":  # constant speed with short, hard ramps (15% of the move each)
        r = 0.15
        v = 1.0 / (1.0 - r)
        return np.where(tau < r, 0.5 * v / r * tau**2,
                        np.where(tau > 1 - r, 1.0 - 0.5 * v / r * (1 - tau) ** 2, v * (tau - r / 2)))
    if profile == "linear":
        return tau
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def yaw_quat(psi, approach="top", side_dir=None):
    """Hand orientation quaternion (w, x, y, z).

    top:  hand z straight down, hand x along gripper yaw psi.
    side: hand z horizontal along side_dir (the approach direction, a unit xy vector), hand x straight
          down, so the fingers close horizontally across the approach direction.
    """
    if approach == "side":
        dx, dy = side_dir
        z = np.array([dx, dy, 0.0])
        x = np.array([0.0, 0.0, -1.0])
    else:
        x = np.array([np.cos(psi), np.sin(psi), 0.0])
        z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    mat = np.column_stack([x, y, z]).reshape(-1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat)
    return q


def quat_slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


class Arm:
    """IK and trajectory planning for the Panda in a compiled model (any model built on tidybot_scene.xml)."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)  # private scratch state for IK
        self.hand_id = model.body("hand").id
        jids = [model.joint(j).id for j in ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo = model.jnt_range[jids, 0].copy()
        self.hi = model.jnt_range[jids, 1].copy()
        self.limited = model.jnt_limited[jids].astype(bool)
        self._base_xy = model.body("link0").pos[:2] + model.body("panda_arm").pos[:2]
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ kinematics
    def _set_q(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def _tcp(self):
        d = self.data
        return d.xpos[self.hand_id] + d.xmat[self.hand_id].reshape(3, 3)[:, 2] * TCP_OFFSET

    def fk(self, q):
        """-> (tcp_pos, hand_quat) for arm joint angles q."""
        self._set_q(q)
        return self._tcp().copy(), self.data.xquat[self.hand_id].copy()

    def ik(self, pos, quat, q_init, iters=500, damping=1e-3, pos_tol=1e-3, rot_tol=1e-2):
        """Damped least squares IK for the TCP position and hand orientation. -> (q, ok).
        quat=None solves for the position only (the hand orientation is left free)."""
        target_pos = np.asarray(pos, dtype=float)
        free = quat is None
        if not free:
            target_quat = np.asarray(quat, dtype=float)
            target_quat = target_quat / np.linalg.norm(target_quat)
        q = np.array(q_init, dtype=float)
        neg, diff, rot_err = np.empty(4), np.empty(4), np.zeros(3)
        for _ in range(iters):
            self._set_q(q)
            tcp = self._tcp()
            if not free:
                mujoco.mju_negQuat(neg, self.data.xquat[self.hand_id])
                mujoco.mju_mulQuat(diff, target_quat, neg)
                mujoco.mju_quat2Vel(rot_err, diff, 1.0)
            err = np.concatenate([target_pos - tcp, rot_err])
            if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
                return q, True
            mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, tcp, self.hand_id)
            if free:
                J, err = self._jacp[:, self.dadr], err[:3]
            else:
                J = np.vstack([self._jacp[:, self.dadr], self._jacr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(err)), err)
            q = q + np.clip(dq, -0.2, 0.2)
            q[self.limited] = np.clip(q[self.limited], self.lo[self.limited], self.hi[self.limited])
        return q, False

    def solve(self, pos, quat, q_seed, approach="top"):
        """IK from the current seed first, then from canonical seeds turned toward the target.
        -> (q, ok); among successes, the one closest to q_seed."""
        q_seed = np.asarray(q_seed, float)
        base_yaw = np.arctan2(pos[1] - self._base_xy[1], pos[0] - self._base_xy[0])
        seeds = [q_seed]
        for s in (SIDE_SEEDS if approach == "side" else TOP_SEEDS):
            s = np.array(s, float)
            s[0] = base_yaw
            seeds.append(s)
        best = None
        for s in seeds:
            q, ok = self.ik(pos, quat, s)
            if ok:
                cost = np.linalg.norm(q - q_seed)
                if best is None or cost < best[1]:
                    best = (q, cost)
                if s is q_seed and cost < 1.0:
                    break
        return (best[0], True) if best else (q_seed, False)

    # ------------------------------------------------------------------ trajectories
    def joint_path(self, q0, q1, speed, dt):
        """Plain joint-space interpolation (the hand may tilt on the way). -> (N, 7) joint targets."""
        sp = SPEEDS[speed]
        p0, _ = self.fk(q0)
        p1, _ = self.fk(q1)
        T = max(sp["t_min"], np.linalg.norm(p1 - p0) / sp["v"], np.max(np.abs(q1 - q0)) / sp["w"])
        s = time_scaling(max(1, int(round(T / dt))), sp["profile"])[:, None]
        return q0 + s * (q1 - q0)

    def cartesian_path(self, q0, p1, quat1, speed, dt, waypoint_dt=0.02):
        """Straight TCP line from the current pose to (p1, quat1), orientation slerped (constant when
        quat1 equals the start orientation). -> ((N, 7) joint targets, ok)."""
        sp = SPEEDS[speed]
        p0, quat0 = self.fk(q0)
        p1 = np.asarray(p1, float)
        ang = 2 * np.arccos(min(1.0, abs(float(np.dot(quat0, quat1)))))
        T = max(sp["t_min"], np.linalg.norm(p1 - p0) / sp["v"], ang / sp["w"])
        n_way = max(2, int(np.ceil(T / waypoint_dt)))
        s_way = time_scaling(n_way, sp["profile"])
        qs, q, ok = [np.array(q0, float)], np.array(q0, float), True
        for s in s_way:
            q, ok_i = self.ik(p0 + s * (p1 - p0), quat_slerp(quat0, quat1, s), q, iters=200)
            ok = ok and ok_i
            qs.append(q)
        qs = np.array(qs)
        # resample the IK waypoints (uniform in time) to the control rate
        t_way = np.linspace(0.0, T, len(qs))
        t = np.arange(1, max(1, int(round(T / dt))) + 1) * dt
        out = np.column_stack([np.interp(t, t_way, qs[:, j]) for j in range(7)])
        return out, ok
