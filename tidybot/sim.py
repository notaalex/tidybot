"""The MuJoCo digital twin: Panda pick and place with handling profiles, ground truth, metrics.

No AI in here. Build with Sim.from_spec(spec); everything runs in the thread that built it (MuJoCo
renderers hold an OpenGL context that belongs to that thread).

Quick glossary:
  - freejoint: lets a body move freely. Its state is data.qpos [x, y, z, qw, qx, qy, qz] + 6 velocities.
  - weld: an equality constraint that glues the grasped object to the Panda hand at the pose it had
    when the fingers closed, so the arm's real accelerations and tilts act on the object and its contents.
  - mj_step: advance physics by one timestep (1 ms here).
"""
import math
import time

import mujoco
import numpy as np

from . import scene
from .arm import PARK_Q, TCP_OFFSET, Arm, yaw_quat

CAREFUL = {"approach": "top", "yaw_deg": 0, "speed": "slow", "keep_upright": True, "grip": "gentle",
           "release_height_cm": 1}
# Finger squeeze past the object's width (m): a gentle grip barely touches, a firm one presses hard.
SQUEEZE = {"gentle": 0.0005, "normal": 0.002, "firm": 0.006}
GLASSES_SLIP_DEG = 20.0
GLASSES_BREAK_CM = 3.0
CLEAR_Z = 0.16           # carried objects' bottoms stay this far above the table (the pen cup is 12 cm tall)
FINGER_CLEAR = 0.012     # TCP at least this far above the table (fingertips just clear it)
SETTLE_S = 0.3
LIVE_FPS = 20          # live-camera frames per sim second (frame_every=None)


def _handling(h):
    out = dict(CAREFUL)
    for k, v in (h or {}).items():
        if k in out and v is not None:
            out[k] = v
    out["speed"] = out["speed"] if out["speed"] in ("slow", "normal", "fast") else "slow"
    out["approach"] = out["approach"] if out["approach"] in ("top", "side") else "top"
    out["grip"] = out["grip"] if out["grip"] in SQUEEZE else "gentle"
    out["keep_upright"] = bool(out["keep_upright"])
    out["yaw_deg"] = float(out["yaw_deg"] or 0.0)
    out["release_height_cm"] = min(max(float(out["release_height_cm"] or 0.0), 0.0), 10.0)
    return out


def _wrap_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


class Sim:
    def __init__(self, model, layout, spec=None, slip_prob=0.2, seed=0, on_frame=None, frame_every=None,
                 live_camera="fixed", live_size=(480, 360), realtime=0.0):
        self.model, self.layout, self.spec = model, layout, spec or {}
        self.data = mujoco.MjData(model)
        self.rng = np.random.default_rng(seed)
        self.slip_prob = float(slip_prob)
        if frame_every is None:
            frame_every = round(1.0 / (LIVE_FPS * model.opt.timestep))
        self.on_frame, self.frame_every = on_frame, max(1, int(frame_every))
        self.live_camera, self.live_size = live_camera, tuple(live_size)
        self.realtime = float(realtime)  # >0: pace sim time to wall time x this factor (live demos)
        self.dt = model.opt.timestep
        self.log = []  # human-readable motion log (warnings, slips, breaks)

        self.arm = Arm(model)
        self.arm_act = np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self.finger_act = model.actuator("actuator8").id
        self.finger_q = np.array([model.jnt_qposadr[model.joint(j).id] for j in ("finger_joint1", "finger_joint2")])
        self.hand_id = model.body("hand").id

        self.containers = layout["containers"]
        self.objects = {p["body_name"]: p for p in layout["objects"]}
        self.by_name = {}
        for p in layout["objects"]:
            for key in (p["name"], p["body_name"], str(p["id"])):
                self.by_name.setdefault(str(key).lower(), p["body_name"])
        self.body_id = {b: model.body(b).id for b in self.objects}
        self.weld = {b: model.equality(f"grasp_{b}").id for b in layout.get("movable", [])}
        self.movable = set(layout.get("movable", []))
        self.ball_ids = {b: [model.body(n).id for n in p.get("balls", [])] for b, p in self.objects.items()}
        self._geoms = {b: list(range(model.body_geomadr[i], model.body_geomadr[i] + model.body_geomnum[i]))
                       for b, i in self.body_id.items()}
        self.attached = None   # body name of the object welded to the hand, or None
        self.broken = []       # display names of broken objects
        self._grasp = None     # what the last pick did, used by place
        self._renderers = {}
        self._nstep = 0
        self._t0 = None

        d = self.data
        d.qpos[self.arm.qadr] = PARK_Q
        d.qpos[self.finger_q] = 0.04
        d.ctrl[self.arm_act] = PARK_Q
        d.ctrl[self.finger_act] = 255
        self._q_cmd = PARK_Q.copy()
        mujoco.mj_forward(model, d)
        self._hold(1.0, frames=False)  # let the liquid and the objects settle

    @classmethod
    def from_spec(cls, spec, slip_prob=0.2, seed=0, on_frame=None, frame_every=None, **kw):
        """Build the twin for a sim spec. on_frame(rgb) gets live-camera frames every frame_every
        physics steps while the arm moves (None: LIVE_FPS frames per sim second)."""
        model, layout = scene.build_model(spec)
        return cls(model, layout, spec, slip_prob=slip_prob, seed=seed, on_frame=on_frame, frame_every=frame_every, **kw)

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    # ------------------------------------------------------------------ rendering
    def _renderer(self, w, h, kind="rgb"):
        key = (w, h, kind)
        if key not in self._renderers:
            r = mujoco.Renderer(self.model, height=h, width=w)
            if kind == "depth":
                r.enable_depth_rendering()
            elif kind == "seg":
                r.enable_segmentation_rendering()
            self._renderers[key] = r
        return self._renderers[key]

    def render(self, camera="overhead", w=640, h=480):
        r = self._renderer(w, h)
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def render_depth(self, camera="overhead", w=640, h=480):
        r = self._renderer(w, h, "depth")
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def render_segmentation(self, camera="overhead", w=640, h=480):
        """-> (H, W) int array: the spec object id seen at each pixel (liquid balls count as their cup), -1 elsewhere."""
        r = self._renderer(w, h, "seg")
        r.update_scene(self.data, camera=camera)
        seg = r.render()
        if not hasattr(self, "_geom_obj"):
            lut = np.full(self.model.ngeom, -1, dtype=np.int64)
            for b, p in self.objects.items():
                bodies = {self.body_id[b], *self.ball_ids.get(b, [])}
                lut[np.isin(self.model.geom_bodyid, list(bodies))] = int(p["id"])
            self._geom_obj = lut
        out = np.full(seg.shape[:2], -1, dtype=np.int64)
        is_geom = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
        out[is_geom] = self._geom_obj[seg[..., 0][is_geom]]
        return out

    # ------------------------------------------------------------------ stepping
    def _step(self, frames=True):
        mujoco.mj_step(self.model, self.data)
        self._nstep += 1
        if frames and self.on_frame is not None and self._nstep % self.frame_every == 0:
            self.on_frame(self.render(self.live_camera, *self.live_size))
            if self.realtime > 0:
                if self._t0 is None:
                    self._t0 = (time.perf_counter(), self.data.time)
                ahead = (self.data.time - self._t0[1]) / self.realtime - (time.perf_counter() - self._t0[0])
                if ahead > 0:
                    time.sleep(ahead)
                elif ahead < -0.5:
                    self._t0 = (time.perf_counter(), self.data.time)

    def _hold(self, seconds, frames=True):
        for _ in range(int(round(seconds / self.dt))):
            self._step(frames)

    def _follow(self, qs, finger_from=None, finger_to=None):
        n = len(qs)
        for i, q in enumerate(qs):
            self.data.ctrl[self.arm_act] = q
            if finger_to is not None:
                self.data.ctrl[self.finger_act] = finger_from + (finger_to - finger_from) * (i + 1) / n
            self._step()
        if n:
            self._q_cmd = np.array(qs[-1])

    def _fingers(self, width, seconds=0.25):
        """Ramp the finger opening to `width` (m between the pads) while holding the arm still."""
        target = float(np.clip(width / 2 / 0.04 * 255, 0, 255))
        start = float(self.data.ctrl[self.finger_act])
        self._follow([self._q_cmd] * max(1, int(seconds / self.dt)), start, target)

    def _move(self, pos, quat, speed, cartesian, approach="top"):
        """Move the TCP to pos with hand orientation quat. Cartesian: straight line with the
        orientation interpolated about the vertical only; else plain joint-space interpolation.
        quat=None: no orientation goal at all (how a planner that ignores keep_upright moves)."""
        q0 = self._q_cmd
        if quat is None:  # orientation left free: position-only IK, joint-space path (the hand may tilt)
            q1, ok = self.arm.ik(pos, None, q0)
            if ok:
                self._follow(self.arm.joint_path(q0, q1, speed, self.dt))
            return ok
        if cartesian:
            qs, ok = self.arm.cartesian_path(q0, pos, quat, speed, self.dt)
            if ok:
                self._follow(qs)
                return True
        q1, ok = self.arm.solve(pos, quat, q0, approach)
        if not ok:
            return False
        self._follow(self.arm.joint_path(q0, q1, speed, self.dt))
        return True

    def _tcp(self):
        d = self.data
        return d.xpos[self.hand_id] + d.xmat[self.hand_id].reshape(3, 3)[:, 2] * TCP_OFFSET

    def _hand_quat(self):
        return self.data.xquat[self.hand_id].copy()

    def _go_park(self):
        tcp = self._tcp()
        if tcp[2] < scene.TABLE_Z + 0.2:
            self._move(tcp + [0, 0, 0.12], self._hand_quat(), "normal", True)
        self._follow(self.arm.joint_path(self._q_cmd, PARK_Q, "normal", self.dt))

    # ------------------------------------------------------------------ geometry helpers
    def _aabb(self, body):
        """World axis-aligned box (min, max) around a body's geoms."""
        m, d = self.model, self.data
        pts = []
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        for g in self._geoms[body]:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            pts.append(d.geom_xpos[g] + (c + signs * h) @ R.T)
        pts = np.vstack(pts)
        return pts.min(0), pts.max(0)

    def _yaw(self, body):
        R = self.data.xmat[self.body_id[body]].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def _footprint_contains(self, body, xy, margin):
        p = self.objects[body]
        hx, hy = scene.footprint_half(p)
        bid = self.body_id[body]
        R = self.data.xmat[bid].reshape(3, 3)
        d = np.asarray(xy[:2]) - self.data.xpos[bid][:2]
        lx, ly = d @ R[:2, 0], d @ R[:2, 1]
        return abs(lx) <= hx + margin and abs(ly) <= hy + margin, math.hypot(lx, ly)

    def _object_at(self, xyz, margin=0.012):
        """The approved object under the gripper at xyz (closest center), or None."""
        best = None
        for b in self.movable:
            inside, dist = self._footprint_contains(b, xyz, margin)
            if inside and (best is None or dist < best[1]):
                best = (b, dist)
        return best[0] if best else None

    def _surface_z(self, x, y, hx, hy, exclude=None):
        """Highest surface under the footprint [x +- hx, y +- hy] (ray casts straight down)."""
        top = scene.TABLE_Z
        grp = np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8)
        gid = np.zeros(1, dtype=np.int32)
        ex = self.body_id[exclude] if exclude else -1
        for fx in (-0.8, 0.0, 0.8):
            for fy in (-0.8, 0.0, 0.8):
                pnt = np.array([x + fx * hx, y + fy * hy, scene.TABLE_Z + 0.5])
                dist = mujoco.mj_ray(self.model, self.data, pnt, np.array([0.0, 0.0, -1.0]), grp, 1, ex, gid)
                if dist >= 0:
                    top = max(top, pnt[2] - dist)
        return top

    def _which_container(self, pos):
        for name, c in self.containers.items():
            cx, cy = c["xy"]
            ih = c["inner_half"] + 0.005
            if abs(pos[0] - cx) <= ih and abs(pos[1] - cy) <= ih and pos[2] <= scene.TABLE_Z + c["wall_h"] + 0.08:
                return name
        return None

    # ------------------------------------------------------------------ grasp
    def _attach(self, body):
        m, d = self.model, self.data
        e = self.weld[body]
        hb, ob = self.hand_id, self.body_id[body]
        R1 = d.xmat[hb].reshape(3, 3)
        relpos = R1.T @ (d.xpos[ob] - d.xpos[hb])
        neg, relq = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(neg, d.xquat[hb])
        mujoco.mju_mulQuat(relq, neg, d.xquat[ob])
        m.eq_data[e, :11] = np.concatenate([[0, 0, 0], relpos, relq, [1.0]])
        d.eq_active[e] = 1
        self.attached = body

    def _detach(self):
        if self.attached:
            self.data.eq_active[self.weld[self.attached]] = 0
        self.attached = None

    def _grasp_width(self, body, approach, across):
        p = self.objects[body]
        if p["kind"] == "cup":
            return 2 * (p["r_in"] + scene.CUP_WALL_T)
        if p["kind"] == "glasses":
            return 0.006  # pinch the bridge
        lo, hi = None, None
        m, d = self.model, self.data
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        for g in self._geoms[body]:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            pts = d.geom_xpos[g] + (c + signs * h) @ d.geom_xmat[g].reshape(3, 3).T
            proj = pts[:, :2] @ across
            lo = proj.min() if lo is None else min(lo, proj.min())
            hi = proj.max() if hi is None else max(hi, proj.max())
        if p["kind"] in ("cylinder", "ellipsoid"):
            return min(hi - lo, p["dims"][1])
        return hi - lo

    def pick(self, xyz, handling) -> bool:
        """Open -> above -> down -> close -> attach (unless it slips) -> lift. Returns whether an
        object is now held (for logs only; success is judged by the brain from images)."""
        h = _handling(handling)
        if self.attached:
            self._detach()
        xyz = np.asarray(xyz, float)
        body = self._object_at(xyz)
        approach = h["approach"]
        if body:
            lo, hi = self._aabb(body)
            x, y = float(xyz[0]), float(xyz[1])
            p = self.objects[body]
            if p["kind"] == "glasses":  # the hand goes to the bridge
                bid = self.body_id[body]
                br = self.data.xpos[bid] + self.data.xmat[bid].reshape(3, 3) @ np.array(p["bridge_local"])
                x, y = float(br[0]), float(br[1])
            if p["kind"] in ("cup", "cylinder"):  # round things: center the fingers on the axis
                c = self.data.xpos[self.body_id[body]]
                x, y = float(c[0]), float(c[1])
            obj_yaw, bottom, top = self._yaw(body), float(lo[2]), float(hi[2])
        else:
            x, y = float(xyz[0]), float(xyz[1])
            obj_yaw, top = 0.0, max(float(xyz[2]), scene.TABLE_Z + 0.01)
            bottom = scene.TABLE_Z
        psi = obj_yaw + math.radians(h["yaw_deg"])
        base = np.array(scene.ARM_BASE_XY)
        side_dir = np.array([x, y]) - base
        side_dir = side_dir / (np.linalg.norm(side_dir) + 1e-9)
        grasp = None
        if approach == "side":
            z = max(bottom + 0.5 * (top - bottom), scene.TABLE_Z + FINGER_CLEAR)
            quat = yaw_quat(0, "side", side_dir)
            pos = np.array([x, y, z])
            pre = np.concatenate([pos[:2] - side_dir * 0.10, [z]])
            q_pre, ok1 = self.arm.solve(pre, quat, self._q_cmd, "side")
            q_g, ok2 = self.arm.solve(pos, quat, q_pre, "side")
            if ok1 and ok2:
                grasp = {"approach": "side", "pos": pos, "pre": pre, "quat": quat, "dir": side_dir,
                         "across": np.array([-side_dir[1], side_dir[0]])}
            else:
                self.log.append(f"side approach unreachable at ({x:.2f}, {y:.2f}): using top approach")
                approach = "top"
        if grasp is None:
            z = max(top - 0.02, bottom + FINGER_CLEAR, scene.TABLE_Z + FINGER_CLEAR)
            pos = np.array([x, y, z])
            pre = np.array([x, y, max(z + 0.10, top + 0.06)])
            best = None
            for cand in (psi, psi + math.pi):  # the hand is symmetric: take the wrist-friendly yaw
                quat = yaw_quat(_wrap_pi(cand))
                q, ok = self.arm.solve(pre, quat, self._q_cmd)
                if ok and (best is None or np.linalg.norm(q - self._q_cmd) < best[0]):
                    best = (np.linalg.norm(q - self._q_cmd), quat)
            quat = best[1] if best else yaw_quat(psi)
            grasp = {"approach": "top", "pos": pos, "pre": pre, "quat": quat,
                     "across": np.array([-math.sin(psi), math.cos(psi)]), "dir": None}
        grasp.update(body=body, handling=h, offset=float(grasp["pos"][2] - bottom), psi=psi)
        self._grasp = grasp

        approach_speed = "slow" if h["speed"] == "slow" else "normal"
        self._fingers(0.08, 0.15)
        if not self._move(grasp["pre"], grasp["quat"], "normal", False, grasp["approach"]):
            self.log.append(f"cannot reach above ({x:.2f}, {y:.2f})")
            self._go_park()
            return False
        if not self._move(grasp["pos"], grasp["quat"], approach_speed, True, grasp["approach"]):
            self.log.append(f"cannot reach down to ({x:.2f}, {y:.2f})")
        width = self._grasp_width(body, grasp["approach"], grasp["across"]) if body else 0.0
        self._fingers(max(0.0, width - 2 * SQUEEZE[h["grip"]]), 0.3)

        held = False
        if body:
            slip = self.rng.random() < self.slip_prob
            p = self.objects[body]
            if p["kind"] == "glasses":
                err = abs(_wrap_pi(2 * (psi - self._yaw(body)))) / 2  # the frame axis has no direction
                if math.degrees(err) > GLASSES_SLIP_DEG:
                    self.log.append(f"{p['name']}: grasp {math.degrees(err):.0f} deg off the frame axis, it slips")
                    slip = True
            if slip:
                self.log.append(f"{p['name']}: slipped out of the gripper")
            else:
                self._attach(body)
                held = True
        # lift straight up to carrying height
        lift = grasp["pos"].copy()
        lift[2] = scene.TABLE_Z + CLEAR_Z + grasp["offset"]
        if grasp["approach"] == "side" and not held:
            back = grasp["pos"].copy()
            back[:2] -= grasp["dir"] * 0.08
            self._move(back, grasp["quat"], "normal", True, "side")
            lift[:2] = back[:2]
        free = held and not h["keep_upright"]
        if not self._move(lift, None if free else grasp["quat"], h["speed"], not free, grasp["approach"]):
            self._move(lift, grasp["quat"], "normal", False, grasp["approach"])
        return held

    def place(self, container: str, handling) -> None:
        """Carry the held object (or nothing, after a slip) above `container`, lower it to
        release_height_cm above the container floor or its contents, let go, and park."""
        h = _handling(handling)
        c = self.containers[container]
        g = self._grasp or {"approach": "top", "quat": yaw_quat(0.0), "offset": FINGER_CLEAR, "body": None,
                            "dir": None, "handling": h}
        body = self.attached or g["body"]
        if body:
            lo, hi = self._aabb(body)
            hx, hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
        else:
            hx = hy = 0.03
        x, y, surface = self._choose_slot(container, hx, hy, body)
        offset = g["offset"]
        if self.attached:
            offset = float(self._tcp()[2] - self._aabb(self.attached)[0][2])
        z_carry = scene.TABLE_Z + CLEAR_Z + offset
        z_release = surface + h["release_height_cm"] / 100.0 + offset
        quat = g["quat"]
        if g["approach"] == "side":  # turn about the vertical to face the slot; the tilt stays the same
            d = np.array([x, y]) - np.array(scene.ARM_BASE_XY)
            quat = yaw_quat(0, "side", d / np.linalg.norm(d))
        upright = h["keep_upright"]
        carry_quat = quat if (upright or not self.attached) else None  # not upright: the hand may tilt
        ok = self._move([x, y, z_carry], carry_quat, h["speed"], upright, g["approach"])
        if not ok and carry_quat is None:
            ok = self._move([x, y, z_carry], quat, h["speed"], False, g["approach"])
        if not ok:
            self.log.append(f"cannot reach above the {container}; releasing where the arm is")
        else:
            self._move([x, y, z_release], carry_quat, h["speed"], upright, g["approach"]) or \
                self._move([x, y, z_release], quat, h["speed"], upright, g["approach"])
        if h["speed"] != "fast":  # a hurried robot lets go the moment it arrives
            self._hold(0.1)
        held = self.attached
        self._detach()
        self._fingers(0.08, 0.3)
        if held and self.objects[held]["kind"] == "glasses":
            if h["release_height_cm"] > GLASSES_BREAK_CM or h["grip"] == "firm":
                self._break(held, "dropped from %.0f cm" % h["release_height_cm"] if h["release_height_cm"] > GLASSES_BREAK_CM
                            else "squeezed with a firm grip")
        tcp = self._tcp()
        if g["approach"] == "side":
            d = np.array([x, y]) - np.array(scene.ARM_BASE_XY)
            d = d / np.linalg.norm(d)
            self._move(np.concatenate([tcp[:2] - d * 0.08, [tcp[2]]]), self._hand_quat(), "normal", True, "side")
            tcp = self._tcp()
        self._move(tcp + [0, 0, 0.10], self._hand_quat(), "normal", True, g["approach"])
        self._go_park()
        self._hold(SETTLE_S)
        self._grasp = None

    def place_at(self, xy, handling, z_on=None, yaw_delta=0.0) -> None:
        """Carry the held object (or nothing, after a slip) above table point xy, set it down there (its center on
        xy) at a gentle release height above the table, or above z_on when stacking on another object, let go, park.
        Same handling rules as place; the last few centimeters are always level. yaw_delta: turn the object about
        the vertical by this much on the way (placement.resolve turns a long object 90 degrees to fit a gap)."""
        h = _handling(handling)
        g = self._grasp or {"approach": "top", "quat": yaw_quat(0.0), "offset": FINGER_CLEAR, "body": None,
                            "dir": None, "handling": h}
        x, y = float(xy[0]), float(xy[1])
        offset = g["offset"]
        if self.attached:
            offset = float(self._tcp()[2] - self._aabb(self.attached)[0][2])
        surface = scene.TABLE_Z if z_on is None else float(z_on)
        release = min(h["release_height_cm"], 1.0) / 100.0  # set it down, don't drop it
        z_carry = max(scene.TABLE_Z + CLEAR_Z, surface + 0.08) + offset
        quat = g["quat"]
        if g["approach"] == "side":
            d = np.array([x, y]) - np.array(scene.ARM_BASE_XY)
            quat = yaw_quat(0, "side", d / np.linalg.norm(d))
        elif yaw_delta:  # turn the hand (and the welded object) about the vertical; +-90 give the same footprint
            for dy in (yaw_delta, yaw_delta - math.pi):
                qz, q = np.array([math.cos(dy / 2), 0.0, 0.0, math.sin(dy / 2)]), np.zeros(4)
                mujoco.mju_mulQuat(q, qz, np.asarray(g["quat"], float))
                if self.arm.solve([x, y, z_carry], q, self._q_cmd)[1]:
                    quat = q
                    break
            else:
                self.log.append("cannot turn the object to fit the spot; placing it unturned")
        upright = h["keep_upright"]
        carry_quat = quat if (upright or not self.attached) else None
        ok = self._move([x, y, z_carry], carry_quat, h["speed"], upright, g["approach"])
        if not ok and carry_quat is None:
            ok = self._move([x, y, z_carry], quat, h["speed"], False, g["approach"])
        if ok:
            self._move([x, y, z_carry], quat, "normal", True, g["approach"])  # level the hand above the spot
            if self.attached:  # the grasp point is rarely the object's center: put the center on xy
                c = self.data.xpos[self.body_id[self.attached]]
                tcp = self._tcp()
                x, y = x - float(c[0] - tcp[0]), y - float(c[1] - tcp[1])
            approach_speed = "slow" if h["speed"] == "slow" else "normal"
            z_rel = surface + release + offset
            self._move([x, y, z_rel], quat, approach_speed, True, g["approach"]) or \
                self._move([x, y, z_rel], quat, approach_speed, False, g["approach"])
            # the position servos settle a few cm off the commanded pose: close the loop on the object's xy
            goal = np.array([float(xy[0]), float(xy[1])])
            for _ in range(3):
                self._hold(0.15)
                cur = self.data.xpos[self.body_id[self.attached]][:2] if self.attached else self._tcp()[:2]
                err = goal - cur
                if np.linalg.norm(err) < 0.004:
                    break
                x, y = x + float(err[0]), y + float(err[1])
                self._move([x, y, z_rel], quat, "slow", True, g["approach"])
        else:
            self.log.append(f"cannot reach above ({x:.2f}, {y:.2f}); releasing where the arm is")
        self._hold(0.1)
        held = self.attached
        self._detach()
        self._fingers(0.08, 0.3)
        if held and self.objects[held]["kind"] == "glasses" and h["grip"] == "firm":
            self._break(held, "squeezed with a firm grip")
        tcp = self._tcp()
        if g["approach"] == "side":
            d = np.array([x, y]) - np.array(scene.ARM_BASE_XY)
            d = d / np.linalg.norm(d)
            self._move(np.concatenate([tcp[:2] - d * 0.08, [tcp[2]]]), self._hand_quat(), "normal", True, "side")
            tcp = self._tcp()
        self._move(tcp + [0, 0, 0.10], self._hand_quat(), "normal", True, g["approach"])
        self._go_park()
        self._hold(SETTLE_S)
        self._grasp = None

    def _choose_slot(self, container, hx, hy, body):
        """Lowest free spot in the container for an object of half extents hx, hy (prefers the floor,
        then the center). -> (x, y, surface_z)."""
        c = self.containers[container]
        cx, cy = c["xy"]
        ih = c["inner_half"]
        mx, my = max(0.0, ih - hx - 0.008), max(0.0, ih - hy - 0.008)
        best = None
        for fx in (0.0, -1.0, 1.0, -0.5, 0.5):
            for fy in (0.0, -1.0, 1.0, -0.5, 0.5):
                x, y = cx + fx * mx, cy + fy * my
                s = self._surface_z(x, y, hx, hy, exclude=body)
                key = (round(s / 0.004), math.hypot(x - cx, y - cy))
                if best is None or key < best[0]:
                    best = (key, x, y, s)
        return best[1], best[2], best[3]

    def _break(self, body, why):
        p = self.objects[body]
        if p["name"] in self.broken:
            return
        self.broken.append(p["name"])
        for g in self._geoms[body]:
            self.model.geom_rgba[g, :3] = [0.9, 0.08, 0.08]
        self.log.append(f"{p['name']} broke: {why}")

    # ------------------------------------------------------------------ ground truth
    def resolve(self, name):
        """Body name for a display name, body name, or id; None if unknown."""
        return self.by_name.get(str(name).lower())

    def gt_objects(self) -> list:
        out = []
        for b, p in self.objects.items():
            bid = self.body_id[b]
            pos = self.data.xpos[bid]
            lo, hi = self._aabb(b)
            hx, hy = scene.footprint_half(p)
            out.append({"id": p["id"], "name": p["name"], "body_name": b, "shape": p["shape"],
                        "xy": [round(float(pos[0]), 4), round(float(pos[1]), 4)], "z": round(float(pos[2]), 4),
                        "top_z": round(float(hi[2]), 4), "bottom_z": round(float(lo[2]), 4),
                        "half": [round(hx, 4), round(hy, 4)], "yaw": round(self._yaw(b), 3),
                        "container": None if self.attached == b else self._which_container(pos),
                        "held": self.attached == b, "movable": b in self.movable,
                        "broken": p["name"] in self.broken, "nudged_m": p.get("nudged_m", 0.0)})
        return out

    def gt_in_container(self, name, container) -> bool:
        b = self.resolve(name)
        if b is None or self.attached == b:
            return False
        return self._which_container(self.data.xpos[self.body_id[b]]) == container

    def spilled_by_object(self):
        """{name: (spilled, total)} for every object with liquid balls."""
        out = {}
        for b, ids in self.ball_ids.items():
            if not ids:
                continue
            p = self.objects[b]
            cid = self.body_id[b]
            R = self.data.xmat[cid].reshape(3, 3)
            half = p["half_h"]
            n = 0
            for i in ids:
                loc = R.T @ (self.data.xpos[i] - self.data.xpos[cid])
                inside = (math.hypot(loc[0], loc[1]) <= p["r_in"] + 0.002 and -half - 0.002 <= loc[2] <= half + 2 * scene.BALL_R)
                n += not inside
            out[p["name"]] = (n, len(ids))
        return out

    def metrics(self) -> dict:
        sp = self.spilled_by_object()
        return {"spilled_balls": sum(v[0] for v in sp.values()), "total_balls": sum(v[1] for v in sp.values()),
                "broken": list(self.broken), "spilled_by_object": {k: v[0] for k, v in sp.items()}}
