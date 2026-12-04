"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner, with the sign flipped for roll and yaw joints (and the waist's roll and yaw).
"""

from __future__ import annotations

import torch

from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    PER_JOINT = ("kp", "kd", "armature", "damping", "damping_abs", "frictionloss", "frictionloss_scale")
    """Per-joint sim-context entries (positive scales or magnitudes): mirrored by swapping left and right."""

    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str, link_bodies: list[str] | None = None):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        self.body_perm = None
        if "link_mass" in xi_slices:
            assert link_bodies is not None, "link_mass in the sim context needs the link body names"
            swap = lambda n: n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")  # noqa: E731
            self.body_perm = torch.tensor([link_bodies.index(swap(b)) for b in link_bodies], device=device)
        unknown = set(xi_slices) - {"friction", "joint_offset", "com", "com_mass", "link_mass", *self.PER_JOINT}
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        for name in self.PER_JOINT:
            if name in self.xi_slices:
                sl = self.xi_slices[name]
                out[..., sl] = xi[..., sl][..., self.perm]
        if self.body_perm is not None:
            sl = self.xi_slices["link_mass"]
            out[..., sl] = xi[..., sl][..., self.body_perm]
        return out
