"""Simulation: rendering, scripted pick/place, ground truth. No AI in here. (Milestones M1-M2)

Quick glossary:
  - freejoint: lets a body move freely (3D position + rotation). Its state lives in data.qpos as
    [x, y, z, qw, qx, qy, qz] and its velocity in data.qvel (6 numbers).
  - mocap body: a body you move directly by writing data.mocap_pos; physics never pushes it.
  - mj_step: advance physics by one timestep (2 ms here).
"""
import numpy as np


class Sim:
    PARK = np.array([0.0, 0.75, 0.8])

    def __init__(self, objects, slip_prob=0.2, seed=0):
        """TODO (M1): (self.model, self.data) = scene.build_model(objects); renderer; settle ~200 steps."""
        self.rng = np.random.default_rng(seed)
        self.slip_prob = slip_prob
        self.attached = None  # name of the object currently held, or None
        raise NotImplementedError

    # ---- rendering (M1)
    def render(self, camera="overhead", w=640, h=480):
        raise NotImplementedError

    def render_depth(self, camera="overhead", w=640, h=480):
        raise NotImplementedError

    # ---- motion (M2)
    def move_to(self, xyz, steps=60):
        """Interpolate data.mocap_pos to xyz, mj_step each frame, keep attached object glued to the gripper."""
        raise NotImplementedError

    def set_fingers(self, open_: bool):
        """Change model.body_pos x-offset of finger_l / finger_r (visual only)."""
        raise NotImplementedError

    def pick(self, xyz) -> bool:
        """Hover -> descend -> close -> attach nearest object within 4 cm (unless slip) -> lift.
        Return value is for logs only; success is judged by the Brain."""
        raise NotImplementedError

    def place(self, container: str):
        """Above container -> lower -> detach -> open -> lift -> park -> settle."""
        raise NotImplementedError

    # ---- ground truth (M2)
    def gt_objects(self) -> list:
        raise NotImplementedError

    def gt_in_container(self, name, container) -> bool:
        raise NotImplementedError

    def gt_score(self, goal: dict) -> dict:
        raise NotImplementedError
