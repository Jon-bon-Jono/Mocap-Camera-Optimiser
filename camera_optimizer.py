
#!/usr/bin/env python3
"""Interactive camera placement optimiser for rectangular rooms.

This script places a set of pinhole cameras inside or on the boundary of a
rectangular room and visualises how well they jointly cover a vertical prism
extending from ``z=0`` to ``z=P_h`` above the floor.

What the optimiser does
-----------------------
The optimiser does **not** solve a rigorous global optimisation problem. It uses
a practical scoring function and a stochastic local search:

1.  Sample or mutate candidate camera poses.
2.  Clamp the candidate poses to the allowed placement mode.
3.  Score the candidate by:
    - floor area whose vertical column is visible by at least ``m`` cameras,
    - total visibility count over the floor grid,
    - penalties for small camera-to-camera baseline,
    - penalties when the room centre is not visible,
    - penalties when a camera points out of the room,
    - penalties for violating mount constraints.
4.  Keep the best candidate found.

Coverage definition
-------------------
A floor cell is considered covered by a camera only if **both** points
``(x, y, 0)`` and ``(x, y, P_h)`` project inside the image and lie between the
camera near/far planes. In other words, the script checks whether the full
vertical column is visible, not just a single point on the floor.

Placement modes
---------------
``free``
    Cameras may move anywhere inside the room volume.

``wall_band``
    Each camera is constrained to stay within a small distance of one vertical
    wall, while still being free to move along the wall and in height.

``brackets``
    Each camera is constrained to a small cuboid region around a placeholder
    bracket anchor placed around the room perimeter.

The GUI consists of a Matplotlib figure for the 3D/2D plots plus a small Tk
control panel for parameter entry and action buttons.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

import matplotlib as mpl

# TkAgg is needed because this script combines Matplotlib figures with a Tk
# control window. Set the backend before importing pyplot.
mpl.use("TkAgg", force=True)

import tkinter as tk
from tkinter import ttk

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from tqdm.auto import tqdm

import tomli

from calibration import calibrate_cams_all, R_to_rodrigues

Vec3 = np.ndarray
Mat3 = np.ndarray
VERTICAL_WALLS: tuple[str, str, str, str] = ("xmin", "xmax", "ymin", "ymax")


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------


def rot_from_euler_zyx(yaw: float, pitch: float, roll: float) -> Mat3:
    """Return a world-to-camera rotation matrix from ZYX Euler angles.

    The convention is:

    - yaw   : rotation about world/camera Z,
    - pitch : rotation about Y,
    - roll  : rotation about X,

    applied in the order ``R = Rz @ Ry @ Rx``.
    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    return rz @ ry @ rx


def rodrigues_to_R(rvec: Vec3) -> Mat3:
    """Convert a Rodrigues axis-angle vector to a rotation matrix."""
    rvec = np.asarray(rvec, dtype=float).reshape(3)
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-12:
        return np.eye(3, dtype=float)

    axis = rvec / theta
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=float,
    )
    return np.eye(3, dtype=float) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)

def normalize(v: Vec3, eps: float = 1e-9) -> Vec3:
    """Return a safely normalised vector."""
    v = np.asarray(v, dtype=float)
    norm = float(np.linalg.norm(v))
    return v / (norm if norm > eps else eps)


def euler_zyx_from_R(R: Mat3) -> tuple[float, float, float]:
    """Extract ZYX Euler angles from a rotation matrix.

    This is the same convention used by :func:`rot_from_euler_zyx`.
    """
    yaw = float(math.atan2(R[1, 0], R[0, 0]))
    pitch = float(math.asin(-R[2, 0]))
    roll = float(math.atan2(R[2, 1], R[2, 2]))
    return yaw, pitch, roll


# -----------------------------------------------------------------------------
# Core data models
# -----------------------------------------------------------------------------


class PlacementMode(str, Enum):
    """How camera positions are constrained."""

    FREE = "free"
    WALL_BAND = "wall_band"
    BRACKETS = "brackets"


@dataclass(slots=True)
class Room:
    """Axis-aligned rectangular room bounds in metres."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float

    def clamp_point(self, point: Vec3) -> Vec3:
        """Clamp a 3D point into the room volume."""
        p = np.asarray(point, dtype=float).copy()
        p[0] = np.clip(p[0], self.xmin, self.xmax)
        p[1] = np.clip(p[1], self.ymin, self.ymax)
        p[2] = np.clip(p[2], self.zmin, self.zmax)
        return p

    def grid_xy(self, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a regular XY grid over the room floor.

        Returns
        -------
        X, Y
            Meshgrid arrays.
        XY
            Flattened ``(N, 2)`` array of XY sample locations.
        """
        xs = np.arange(self.xmin, self.xmax + 1e-9, step)
        ys = np.arange(self.ymin, self.ymax + 1e-9, step)
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        XY = np.stack([X.ravel(), Y.ravel()], axis=1)
        return X, Y, XY

    @property
    def center_xy(self) -> tuple[float, float]:
        """Centre of the room in the XY plane."""
        return (self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0


@dataclass(slots=True)
class Camera:
    """Simple pinhole camera model.

    Parameters
    ----------
    K
        3x3 intrinsic matrix.
    C
        Camera centre in world coordinates.
    yaw, pitch, roll
        ZYX Euler angles for the world-to-camera rotation.
    near, far
        Near and far clipping distances used for visibility checks.
    """

    name: str
    K: Mat3
    width: int
    height: int
    C: Vec3
    yaw: float
    pitch: float
    roll: float
    near: float = 0.5
    far: float = 7.0

    @property
    def R(self) -> Mat3:
        """World-to-camera rotation matrix."""
        return rot_from_euler_zyx(self.yaw, self.pitch, self.roll)

    @property
    def t(self) -> Vec3:
        """World-to-camera translation vector used by ``Xc = R @ Xw + t``."""
        return -self.R @ self.C

    def project(self, Xw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points to image pixels.

        Parameters
        ----------
        Xw
            Array of shape ``(N, 3)`` in world coordinates.

        Returns
        -------
        uv
            Pixel coordinates of shape ``(N, 2)``.
        z
            Camera-space depth of shape ``(N,)``.
        """
        Xw = np.asarray(Xw, dtype=float)
        Xc = (self.R @ (Xw.T - self.C.reshape(3, 1))).T
        z = Xc[:, 2]
        x = Xc[:, 0] / (z + 1e-9)
        y = Xc[:, 1] / (z + 1e-9)

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        u = fx * x + cx
        v = fy * y + cy
        uv = np.stack([u, v], axis=1)
        return uv, z

    def visible_mask(self, Xw: np.ndarray) -> np.ndarray:
        """Return a boolean mask for points visible in the image."""
        uv, z = self.project(Xw)
        u, v = uv[:, 0], uv[:, 1]
        in_front = z > self.near
        within_far = z < self.far
        in_image = (u >= 0.0) & (u < self.width) & (v >= 0.0) & (v < self.height)
        return in_front & within_far & in_image

    def frustum_corners_world(self, depth: float) -> tuple[Vec3, np.ndarray]:
        """Return camera centre and image-plane corners at a given depth."""
        Kinv = np.linalg.inv(self.K)
        corners_px = np.array(
            [
                [0.0, 0.0, 1.0],
                [self.width - 1.0, 0.0, 1.0],
                [self.width - 1.0, self.height - 1.0, 1.0],
                [0.0, self.height - 1.0, 1.0],
            ],
            dtype=float,
        ).T
        rays = Kinv @ corners_px
        scale = depth / (rays[2, :] + 1e-9)
        Xc = rays * scale
        Xw = (self.R.T @ Xc) + self.C.reshape(3, 1)
        return self.C.copy(), Xw.T


@dataclass(slots=True)
class BracketConstraint:
    """Placeholder cuboid region within which a camera bracket may move."""

    wall: str
    anchor: Vec3
    xyz_half_range: Vec3
    max_wall_offset: float = 0.15


@dataclass(slots=True)
class MountConstraint:
    """Position constraint for a camera mount."""

    wall: str
    max_wall_offset: float = 0.15
    z_range: tuple[float, float] = (1.5, 2.7)
    bracket: Optional[BracketConstraint] = None


# -----------------------------------------------------------------------------
# Copy helpers
# -----------------------------------------------------------------------------


def clone_camera(cam: Camera) -> Camera:
    """Deep-copy a :class:`Camera`."""
    return Camera(
        name=cam.name,
        K=cam.K.copy(),
        width=int(cam.width),
        height=int(cam.height),
        C=cam.C.copy(),
        yaw=float(cam.yaw),
        pitch=float(cam.pitch),
        roll=float(cam.roll),
        near=float(cam.near),
        far=float(cam.far),
    )


def clone_mounts(mounts: Optional[dict[str, MountConstraint]]) -> Optional[dict[str, MountConstraint]]:
    """Deep-copy the optional mount-constraint mapping."""
    if mounts is None:
        return None

    out: dict[str, MountConstraint] = {}
    for name, mc in mounts.items():
        bracket = None
        if mc.bracket is not None:
            bracket = BracketConstraint(
                wall=str(mc.bracket.wall),
                anchor=np.asarray(mc.bracket.anchor, dtype=float).copy(),
                xyz_half_range=np.asarray(mc.bracket.xyz_half_range, dtype=float).copy(),
                max_wall_offset=float(mc.bracket.max_wall_offset),
            )
        out[name] = MountConstraint(
            wall=str(mc.wall),
            max_wall_offset=float(mc.max_wall_offset),
            z_range=(float(mc.z_range[0]), float(mc.z_range[1])),
            bracket=bracket,
        )
    return out


# -----------------------------------------------------------------------------
# Orientation helpers
# -----------------------------------------------------------------------------


def prism_center(room: Room, Ph: float) -> Vec3:
    """Return the centre of the target vertical prism."""
    return np.array(
        [(room.xmin + room.xmax) / 2.0, (room.ymin + room.ymax) / 2.0, Ph / 2.0],
        dtype=float,
    )


def look_at(cam: Camera, target: Vec3, up: Vec3 | None = None) -> None:
    """Orient ``cam`` so its optical axis points at ``target``.

    The camera ``+Z`` axis is treated as the viewing direction. The function
    builds an orthonormal camera frame from the requested viewing direction and
    an approximate world-up vector.
    """
    up = np.array([0.0, 0.0, 1.0], dtype=float) if up is None else normalize(up)
    z_dir = normalize(np.asarray(target, dtype=float) - cam.C)

    # Avoid the degenerate case where the up vector is parallel to the viewing
    # direction.
    if abs(float(np.dot(z_dir, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0], dtype=float)

    x_dir = normalize(np.cross(up, z_dir))
    y_dir = np.cross(z_dir, x_dir)
    R = np.vstack([x_dir, y_dir, z_dir])

    cam.yaw, cam.pitch, cam.roll = euler_zyx_from_R(R)


def apply_camera_z_roll(cam: Camera, delta: float) -> None:
    """Rotate the camera frame about the world Z axis by ``delta`` radians."""
    c, s = math.cos(delta), math.sin(delta)
    Qz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    Rnew = Qz @ cam.R
    cam.yaw, cam.pitch, cam.roll = euler_zyx_from_R(Rnew)


def snap_roll(cam: Camera, mode: str = "either", tol_deg: float = 5.0) -> None:
    """Snap the image orientation to a landscape/portrait-like roll.

    After a camera is aimed at a target, the roll angle may be arbitrary. This
    helper rotates the camera so the image axes are close to vertical/horizontal
    with respect to world-up.

    Parameters
    ----------
    mode
        ``"landscape"``, ``"portrait"``, or ``"either"``.
    tol_deg
        Soft tolerance used when verifying the snapped result.
    """
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    Rx, Ry, Rz = cam.R.T[:, 0], cam.R.T[:, 1], cam.R.T[:, 2]

    # If the viewing direction is nearly vertical there is no stable notion of
    # image roll with respect to world-up.
    perpendicular_component = np.linalg.norm(up - (up @ Rz) * Rz)
    if perpendicular_component < 1e-6:
        return

    ax = float(Rx @ up)
    ay = float(Ry @ up)
    delta_landscape = math.atan2(ax, ay)
    delta_portrait = -math.atan2(ay, ax)

    candidates: list[float] = []
    if mode in ("either", "landscape"):
        candidates.append(delta_landscape)
    if mode in ("either", "portrait"):
        candidates.append(delta_portrait)

    wrap = lambda angle: (angle + math.pi) % (2.0 * math.pi) - math.pi
    delta = min(candidates, key=lambda angle: abs(wrap(angle)))
    apply_camera_z_roll(cam, delta)

    # Final check: if the projection is still outside the requested tolerance,
    # apply a corrective roll.
    Rx2, Ry2 = cam.R.T[:, 0], cam.R.T[:, 1]
    cos_tol = math.cos(math.radians(tol_deg))
    ok_landscape = abs(float(Ry2 @ up)) >= cos_tol and float(Ry2 @ up) > 0.0
    ok_portrait = abs(float(Rx2 @ up)) >= cos_tol and float(Rx2 @ up) > 0.0

    if mode == "landscape" and not ok_landscape:
        apply_camera_z_roll(cam, math.atan2(float(Rx2 @ up), float(Ry2 @ up)))
    elif mode == "portrait" and not ok_portrait:
        apply_camera_z_roll(cam, -math.atan2(float(Ry2 @ up), float(Rx2 @ up)))


def aim_all_at_mid_prism(cams: list[Camera], room: Room, Ph: float) -> None:
    """Aim all cameras at the centre of the target prism."""
    target = prism_center(room, Ph)
    for cam in cams:
        look_at(cam, target)
        snap_roll(cam)


# -----------------------------------------------------------------------------
# Constraint helpers
# -----------------------------------------------------------------------------


def wall_distance_map_xy(point: Vec3, room: Room) -> dict[str, float]:
    """Return distance from ``point`` to each vertical wall in the XY plane."""
    p = np.asarray(point, dtype=float)
    return {
        "xmin": abs(p[0] - room.xmin),
        "xmax": abs(room.xmax - p[0]),
        "ymin": abs(p[1] - room.ymin),
        "ymax": abs(room.ymax - p[1]),
    }


def nearest_vertical_wall_name(point: Vec3, room: Room) -> str:
    """Return the nearest vertical wall name for an XY point."""
    distances = wall_distance_map_xy(point, room)
    return min(distances, key=distances.get)


def clamp_all_cameras_to_room(cams: list[Camera], room: Room) -> None:
    """Clamp all camera centres into the room volume."""
    for cam in cams:
        cam.C[:] = room.clamp_point(cam.C)


def clamp_point_to_mount(point: Vec3, room: Room, mount: MountConstraint) -> Vec3:
    """Project a point into a mount's feasible region."""
    p = np.asarray(point, dtype=float).copy()

    if mount.bracket is not None:
        lo = mount.bracket.anchor - mount.bracket.xyz_half_range
        hi = mount.bracket.anchor + mount.bracket.xyz_half_range
        p = np.minimum(np.maximum(p, lo), hi)

    p[2] = np.clip(p[2], mount.z_range[0], mount.z_range[1])

    if mount.wall == "xmin":
        p[0] = np.clip(p[0], room.xmin, room.xmin + mount.max_wall_offset)
        p[1] = np.clip(p[1], room.ymin, room.ymax)
    elif mount.wall == "xmax":
        p[0] = np.clip(p[0], room.xmax - mount.max_wall_offset, room.xmax)
        p[1] = np.clip(p[1], room.ymin, room.ymax)
    elif mount.wall == "ymin":
        p[1] = np.clip(p[1], room.ymin, room.ymin + mount.max_wall_offset)
        p[0] = np.clip(p[0], room.xmin, room.xmax)
    elif mount.wall == "ymax":
        p[1] = np.clip(p[1], room.ymax - mount.max_wall_offset, room.ymax)
        p[0] = np.clip(p[0], room.xmin, room.xmax)
    else:
        raise ValueError(f"Unknown wall '{mount.wall}'")

    return room.clamp_point(p)


def project_camera_to_mount(cam: Camera, room: Room, mount: MountConstraint) -> None:
    """Clamp a camera centre to its mount constraint."""
    cam.C[:] = clamp_point_to_mount(cam.C, room, mount)


def perimeter_anchor_positions(
    room: Room,
    N: int,
    z: float,
    wall_offset: float = 0.0,
) -> list[tuple[Vec3, str]]:
    """Place ``N`` anchors approximately uniformly around the room perimeter."""
    width = room.xmax - room.xmin
    depth = room.ymax - room.ymin
    perimeter = 2.0 * (width + depth)
    ts = np.linspace(0.0, perimeter, N, endpoint=False)

    anchors: list[tuple[Vec3, str]] = []
    for t in ts:
        if t < width:
            x = room.xmin + t
            y = room.ymin + wall_offset
            wall = "ymin"
        elif t < width + depth:
            x = room.xmax - wall_offset
            y = room.ymin + (t - width)
            wall = "xmax"
        elif t < 2.0 * width + depth:
            x = room.xmax - (t - (width + depth))
            y = room.ymax - wall_offset
            wall = "ymax"
        else:
            x = room.xmin + wall_offset
            y = room.ymax - (t - (2.0 * width + depth))
            wall = "xmin"
        anchors.append((np.array([x, y, z], dtype=float), wall))
    return anchors


def build_mounts_for_mode(
    cams: list[Camera],
    room: Room,
    Ph: float,
    mode: PlacementMode,
    max_wall_offset: float = 0.15,
    z_range: Optional[tuple[float, float]] = None,
    bracket_half_range: tuple[float, float, float] = (0.05, 0.15, 0.15),
) -> Optional[dict[str, MountConstraint]]:
    """Build or rebuild per-camera mount constraints for the chosen mode."""
    if mode == PlacementMode.FREE:
        return None

    if z_range is None:
        z_range = (1.5, max(1.5, room.zmax - 0.1))

    mounts: dict[str, MountConstraint] = {}

    if mode == PlacementMode.WALL_BAND:
        for cam in cams:
            mounts[cam.name] = MountConstraint(
                wall=nearest_vertical_wall_name(cam.C, room),
                max_wall_offset=max_wall_offset,
                z_range=z_range,
                bracket=None,
            )
        return mounts

    z_anchor = min(z_range[1], max(z_range[0], max(Ph * 1.2, room.zmin + 0.2)))
    anchors = perimeter_anchor_positions(room, len(cams), z_anchor, wall_offset=0.0)
    half_range = np.asarray(bracket_half_range, dtype=float)

    for cam, (anchor, wall) in zip(cams, anchors):
        anchor = np.asarray(anchor, dtype=float).copy()
        if wall == "xmin":
            anchor[0] = room.xmin
        elif wall == "xmax":
            anchor[0] = room.xmax
        elif wall == "ymin":
            anchor[1] = room.ymin
        elif wall == "ymax":
            anchor[1] = room.ymax

        mounts[cam.name] = MountConstraint(
            wall=wall,
            max_wall_offset=max_wall_offset,
            z_range=z_range,
            bracket=BracketConstraint(
                wall=wall,
                anchor=anchor,
                xyz_half_range=half_range.copy(),
                max_wall_offset=max_wall_offset,
            ),
        )
    return mounts


def apply_position_constraints(
    cams: list[Camera],
    room: Room,
    placement_mode: PlacementMode,
    mounts: Optional[dict[str, MountConstraint]],
) -> None:
    """Clamp all cameras to the feasible region of the current placement mode."""
    if placement_mode == PlacementMode.FREE or mounts is None:
        clamp_all_cameras_to_room(cams, room)
        return

    for cam in cams:
        project_camera_to_mount(cam, room, mounts[cam.name])


def project_point_for_mode(
    point: Vec3,
    room: Room,
    placement_mode: PlacementMode,
    mount: Optional[MountConstraint],
) -> Vec3:
    """Clamp a point according to the active placement mode."""
    if placement_mode == PlacementMode.FREE or mount is None:
        return room.clamp_point(point)
    return clamp_point_to_mount(point, room, mount)


def candidate_move_dirs(
    placement_mode: PlacementMode,
    mount: Optional[MountConstraint],
) -> list[Vec3]:
    """Return local search directions valid for a camera under the current mode.

    These directions are used by ``enforce_baseline`` to try small moves that
    separate cameras while staying inside the feasible subspace.
    """
    dirs: list[Vec3] = []

    def add_axis(v: list[float] | tuple[float, float, float]) -> None:
        vec = np.asarray(v, dtype=float)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            unit = vec / norm
            dirs.append(unit)
            dirs.append(-unit)

    if placement_mode == PlacementMode.FREE or mount is None:
        add_axis((1.0, 0.0, 0.0))
        add_axis((0.0, 1.0, 0.0))
        add_axis((0.0, 0.0, 1.0))
        add_axis((1.0, 1.0, 0.0))
        add_axis((1.0, 0.0, 1.0))
        add_axis((0.0, 1.0, 1.0))
        return dirs

    if mount.bracket is not None:
        add_axis((1.0, 0.0, 0.0))
        add_axis((0.0, 1.0, 0.0))
        add_axis((0.0, 0.0, 1.0))
        add_axis((1.0, 1.0, 0.0))
        add_axis((1.0, 0.0, 1.0))
        add_axis((0.0, 1.0, 1.0))
        return dirs

    if mount.wall in ("xmin", "xmax"):
        add_axis((0.0, 1.0, 0.0))
        add_axis((0.0, 0.0, 1.0))
        add_axis((0.0, 1.0, 1.0))
        add_axis((0.0, 1.0, -1.0))
    elif mount.wall in ("ymin", "ymax"):
        add_axis((1.0, 0.0, 0.0))
        add_axis((0.0, 0.0, 1.0))
        add_axis((1.0, 0.0, 1.0))
        add_axis((1.0, 0.0, -1.0))

    return dirs


def camera_satisfies_mount(
    cam: Camera,
    room: Room,
    mount: MountConstraint,
    atol: float = 1e-9,
) -> bool:
    """Check whether a camera centre currently satisfies its mount constraint."""
    p = cam.C
    if not (room.xmin - atol <= p[0] <= room.xmax + atol):
        return False
    if not (room.ymin - atol <= p[1] <= room.ymax + atol):
        return False
    if not (room.zmin - atol <= p[2] <= room.zmax + atol):
        return False
    if not (mount.z_range[0] - atol <= p[2] <= mount.z_range[1] + atol):
        return False

    if mount.wall == "xmin":
        if not (room.xmin - atol <= p[0] <= room.xmin + mount.max_wall_offset + atol):
            return False
    elif mount.wall == "xmax":
        if not (room.xmax - mount.max_wall_offset - atol <= p[0] <= room.xmax + atol):
            return False
    elif mount.wall == "ymin":
        if not (room.ymin - atol <= p[1] <= room.ymin + mount.max_wall_offset + atol):
            return False
    elif mount.wall == "ymax":
        if not (room.ymax - mount.max_wall_offset - atol <= p[1] <= room.ymax + atol):
            return False
    else:
        return False

    if mount.bracket is not None:
        lo = mount.bracket.anchor - mount.bracket.xyz_half_range - atol
        hi = mount.bracket.anchor + mount.bracket.xyz_half_range + atol
        if np.any(p < lo) or np.any(p > hi):
            return False

    return True


def all_cameras_satisfy_mode(
    cams: list[Camera],
    room: Room,
    placement_mode: PlacementMode,
    mounts: Optional[dict[str, MountConstraint]],
) -> bool:
    """Check whether all cameras satisfy the active placement constraints."""
    if placement_mode == PlacementMode.FREE or mounts is None:
        return True
    return all(camera_satisfies_mount(cam, room, mounts[cam.name]) for cam in cams)


# -----------------------------------------------------------------------------
# Layout generation
# -----------------------------------------------------------------------------


def default_intrinsics(width: int = 1920, height: int = 1200, focal: float = 2000.0) -> tuple[Mat3, int, int]:
    """Return a basic pinhole intrinsic matrix centred on the image."""
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=float)
    return K, width, height


def random_target_in_room(room: Room, Ph: float) -> Vec3:
    """Sample a target point somewhere inside the room/prism volume."""
    return np.array(
        [
            np.random.uniform(room.xmin + 0.2, room.xmax - 0.2),
            np.random.uniform(room.ymin + 0.2, room.ymax - 0.2),
            np.random.uniform(
                max(room.zmin + 0.2, 0.2),
                min(room.zmax - 0.2, max(0.8, Ph)),
            ),
        ],
        dtype=float,
    )


def random_orientation_toward_room(cam: Camera, room: Room, Ph: float) -> None:
    """Aim a camera at a random target in the room and add small angular noise."""
    target = random_target_in_room(room, Ph)
    look_at(cam, target)
    cam.yaw += np.random.normal(scale=0.30)
    cam.pitch += np.random.normal(scale=0.18)
    snap_roll(cam)


def random_camera_in_room(
    name: str,
    K: Mat3,
    width: int,
    height: int,
    room: Room,
    Ph: float,
    z_cam_range: tuple[float, float] = (1.5, 2.5),
) -> Camera:
    """Sample a camera anywhere inside the room."""
    x = np.random.uniform(room.xmin, room.xmax)
    y = np.random.uniform(room.ymin, room.ymax)
    z = np.random.uniform(max(room.zmin, z_cam_range[0]), min(room.zmax, z_cam_range[1]))
    cam = Camera(
        name=name,
        K=K.copy(),
        width=width,
        height=height,
        C=np.array([x, y, z], dtype=float),
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
    )
    random_orientation_toward_room(cam, room, Ph)
    return cam


def random_camera_on_mount(
    name: str,
    K: Mat3,
    width: int,
    height: int,
    room: Room,
    Ph: float,
    mount: MountConstraint,
) -> Camera:
    """Sample a camera position inside a mount-constrained feasible region."""
    if mount.bracket is not None:
        lo = mount.bracket.anchor - mount.bracket.xyz_half_range
        hi = mount.bracket.anchor + mount.bracket.xyz_half_range
        C = np.random.uniform(lo, hi)
    else:
        z = np.random.uniform(mount.z_range[0], mount.z_range[1])
        if mount.wall == "xmin":
            C = np.array(
                [
                    np.random.uniform(room.xmin, room.xmin + mount.max_wall_offset),
                    np.random.uniform(room.ymin, room.ymax),
                    z,
                ],
                dtype=float,
            )
        elif mount.wall == "xmax":
            C = np.array(
                [
                    np.random.uniform(room.xmax - mount.max_wall_offset, room.xmax),
                    np.random.uniform(room.ymin, room.ymax),
                    z,
                ],
                dtype=float,
            )
        elif mount.wall == "ymin":
            C = np.array(
                [
                    np.random.uniform(room.xmin, room.xmax),
                    np.random.uniform(room.ymin, room.ymin + mount.max_wall_offset),
                    z,
                ],
                dtype=float,
            )
        elif mount.wall == "ymax":
            C = np.array(
                [
                    np.random.uniform(room.xmin, room.xmax),
                    np.random.uniform(room.ymax - mount.max_wall_offset, room.ymax),
                    z,
                ],
                dtype=float,
            )
        else:
            raise ValueError(f"Unknown wall '{mount.wall}'")

    cam = Camera(
        name=name,
        K=K.copy(),
        width=width,
        height=height,
        C=np.asarray(C, dtype=float),
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
    )
    project_camera_to_mount(cam, room, mount)
    random_orientation_toward_room(cam, room, Ph)
    return cam


def arrange_ring(cams: list[Camera], room: Room, radius_ratio: float = 0.9) -> None:
    """Place cameras around an ellipse near the room perimeter."""
    cx, cy = room.center_xy
    rx = (room.xmax - room.xmin) * 0.5 * radius_ratio
    ry = (room.ymax - room.ymin) * 0.5 * radius_ratio
    z = room.zmax - 0.5

    for k, cam in enumerate(cams):
        t = 2.0 * math.pi * k / len(cams)
        cam.C[:] = [cx + rx * math.cos(t), cy + ry * math.sin(t), z]


def arrange_perimeter_on_walls(
    cams: list[Camera],
    room: Room,
    mounts: dict[str, MountConstraint],
    wall_offset: float = 0.05,
    z_height: Optional[float] = None,
) -> None:
    """Place cameras around the perimeter while respecting wall-band mounts."""
    if z_height is None:
        z_height = min(room.zmax - 0.2, max(room.zmin + 0.2, 1.8))

    anchors = perimeter_anchor_positions(room, len(cams), z_height, wall_offset=wall_offset)
    for cam, (anchor, wall) in zip(cams, anchors):
        mounts[cam.name].wall = wall
        cam.C[:] = anchor
        project_camera_to_mount(cam, room, mounts[cam.name])


def arrange_on_brackets(
    cams: list[Camera],
    room: Room,
    mounts: dict[str, MountConstraint],
) -> None:
    """Move each camera directly onto its bracket anchor."""
    for cam in cams:
        mount = mounts[cam.name]
        if mount.bracket is not None:
            cam.C[:] = mount.bracket.anchor.copy()
        project_camera_to_mount(cam, room, mount)


# -----------------------------------------------------------------------------
# Coverage and scoring
# -----------------------------------------------------------------------------


def coverage_mask(
    cams: list[Camera],
    XY: np.ndarray,
    Ph: float,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cell visibility count and an ``m``-coverage mask.

    For each floor sample ``(x, y)``, the script checks visibility of both
    ``(x, y, 0)`` and ``(x, y, P_h)``. A camera contributes to the count only if
    both endpoints are visible.
    """
    G = XY.shape[0]
    P0 = np.column_stack([XY, np.zeros(G, dtype=float)])
    P1 = np.column_stack([XY, np.full(G, Ph, dtype=float)])

    counts = np.zeros(G, dtype=np.int32)
    for cam in cams:
        visible_column = cam.visible_mask(P0) & cam.visible_mask(P1)
        counts += visible_column.astype(np.int32)

    return counts, counts >= int(m)


def area_from_mask(mask: np.ndarray, step: float) -> float:
    """Convert a binary floor mask into area in square metres."""
    return float(mask.sum()) * (step * step)


def forward_vec_world(cam: Camera) -> Vec3:
    """Return the camera optical axis in world coordinates."""
    return cam.R.T @ np.array([0.0, 0.0, 1.0], dtype=float)


def nearest_wall_and_normal(point: Vec3, room: Room) -> tuple[float, Vec3]:
    """Return distance to the nearest vertical wall and that wall's outward normal."""
    dx_min = abs(point[0] - room.xmin)
    dx_max = abs(room.xmax - point[0])
    dy_min = abs(point[1] - room.ymin)
    dy_max = abs(room.ymax - point[1])

    distance = dx_min
    normal = np.array([-1.0, 0.0, 0.0], dtype=float)

    if dx_max < distance:
        distance, normal = dx_max, np.array([1.0, 0.0, 0.0], dtype=float)
    if dy_min < distance:
        distance, normal = dy_min, np.array([0.0, -1.0, 0.0], dtype=float)
    if dy_max < distance:
        distance, normal = dy_max, np.array([0.0, 1.0, 0.0], dtype=float)

    return distance, normal


def forward_points_into_room(cam: Camera, room: Room, margin_angle_deg: float = 5.0) -> bool:
    """Check whether the camera roughly points away from the nearest wall.

    This is a soft sanity check. For a wall-mounted camera the XY projection of
    the viewing direction should point into the room rather than back into the
    wall.
    """
    forward_xy = forward_vec_world(cam)[:2]
    if np.linalg.norm(forward_xy) < 1e-9:
        return True

    forward_xy = forward_xy / np.linalg.norm(forward_xy)
    _, wall_normal = nearest_wall_and_normal(cam.C, room)

    cos_margin = math.cos(math.radians(margin_angle_deg))
    return float(forward_xy @ wall_normal[:2]) <= -cos_margin


def center_in_view(cam: Camera, room: Room, Ph: float) -> bool:
    """Check whether the target prism centre lies in the image."""
    centre = prism_center(room, Ph).reshape(1, 3)
    uv, z = cam.project(centre)
    if not (z[0] > cam.near and z[0] < cam.far):
        return False

    u, v = uv[0, 0], uv[0, 1]
    return (0.0 <= u < cam.width) and (0.0 <= v < cam.height)


def score_layout(
    cams: list[Camera],
    room: Room,
    Ph: float,
    m: int,
    step: float,
    dmin: float,
    placement_mode: PlacementMode,
    mounts: Optional[dict[str, MountConstraint]],
) -> float:
    """Score a camera layout.

    Higher is better. The exact weights are heuristic rather than physically
    grounded, so this score is best interpreted as a practical ranking function
    between candidate layouts.
    """
    _, _, XY = room.grid_xy(step)
    counts, mask = coverage_mask(cams, XY, Ph, m)

    score = area_from_mask(mask, step)
    score += 0.02 * float(counts.sum())

    # Penalise pairs that sit too close together.
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            dist = float(np.linalg.norm(cams[i].C - cams[j].C))
            if dist < dmin:
                score -= 4.0 * (dmin - dist) ** 2

    # Encourage every camera to contribute usefully.
    for cam in cams:
        if not center_in_view(cam, room, Ph):
            score -= 8.0
        if not forward_points_into_room(cam, room):
            score -= 5.0

    # Hard-ish penalty for violating placement constraints.
    if placement_mode in (PlacementMode.WALL_BAND, PlacementMode.BRACKETS) and mounts is not None:
        if not all_cameras_satisfy_mode(cams, room, placement_mode, mounts):
            score -= 1e6

    # Light preference for staying near placeholder bracket anchors.
    if placement_mode == PlacementMode.BRACKETS and mounts is not None:
        for cam in cams:
            mount = mounts[cam.name]
            if mount.bracket is not None:
                scale = np.maximum(mount.bracket.xyz_half_range, 1e-6)
                diff = (cam.C - mount.bracket.anchor) / scale
                score -= 0.05 * float(diff @ diff)

    return float(score)


# -----------------------------------------------------------------------------
# Baseline / optimisation helpers
# -----------------------------------------------------------------------------


def enforce_baseline(
    cams: list[Camera],
    dmin: float,
    room: Room,
    placement_mode: PlacementMode,
    mounts: Optional[dict[str, MountConstraint]],
    n_passes: int = 60,
) -> None:
    """Try to separate camera centres until pairwise distance is at least ``dmin``.

    The move is performed by a projected local search. For each violating pair,
    the function tries a small set of admissible move directions for the two
    cameras, projects each proposal back to the feasible region, and keeps the
    proposal that increases pairwise distance the most.

    This avoids the common failure mode where a naive repulsion step is
    immediately cancelled by a wall/bracket projection.
    """
    if len(cams) < 2:
        return

    for _ in range(n_passes):
        improved_any = False
        worst_violation = 0.0

        for i in range(len(cams)):
            for j in range(i + 1, len(cams)):
                ci, cj = cams[i], cams[j]
                dist = float(np.linalg.norm(cj.C - ci.C))
                violation = dmin - dist

                if violation <= 1e-6:
                    continue

                worst_violation = max(worst_violation, violation)

                mount_i = None if mounts is None else mounts[ci.name]
                mount_j = None if mounts is None else mounts[cj.name]

                dirs_i = [np.zeros(3, dtype=float)] + candidate_move_dirs(placement_mode, mount_i)
                dirs_j = [np.zeros(3, dtype=float)] + candidate_move_dirs(placement_mode, mount_j)

                best_dist = dist
                best_pi = ci.C.copy()
                best_pj = cj.C.copy()

                step_scales = (
                    min(0.55 * violation, 0.35 * dmin),
                    min(0.90 * violation, 0.50 * dmin),
                    0.25 * dmin,
                )

                for step_size in step_scales:
                    for di in dirs_i:
                        if np.allclose(di, 0.0):
                            pi = ci.C.copy()
                        else:
                            pi = project_point_for_mode(ci.C + step_size * di, room, placement_mode, mount_i)

                        for dj in dirs_j:
                            if np.allclose(dj, 0.0):
                                if np.allclose(di, 0.0):
                                    continue
                                pj = cj.C.copy()
                            else:
                                pj = project_point_for_mode(cj.C + step_size * dj, room, placement_mode, mount_j)

                            new_dist = float(np.linalg.norm(pj - pi))
                            if new_dist > best_dist + 1e-9:
                                best_dist = new_dist
                                best_pi = pi
                                best_pj = pj

                if best_dist > dist + 1e-6:
                    ci.C[:] = best_pi
                    cj.C[:] = best_pj
                    improved_any = True

        apply_position_constraints(cams, room, placement_mode, mounts)

        if worst_violation <= 1e-6 or not improved_any:
            break


def jitter_one_camera(
    cam: Camera,
    room: Room,
    placement_mode: PlacementMode,
    mount: Optional[MountConstraint],
    sigma_xy: float,
    sigma_z: float,
    sigma_yaw: float,
    sigma_pitch: float,
) -> None:
    """Apply a random local mutation to a single camera pose."""
    if placement_mode == PlacementMode.FREE or mount is None:
        cam.C += np.array(
            [
                np.random.normal(scale=sigma_xy),
                np.random.normal(scale=sigma_xy),
                np.random.normal(scale=sigma_z),
            ],
            dtype=float,
        )
        cam.C[:] = room.clamp_point(cam.C)
    else:
        if mount.bracket is not None:
            cam.C += np.array(
                [
                    np.random.normal(scale=sigma_xy * 0.35),
                    np.random.normal(scale=sigma_xy * 0.35),
                    np.random.normal(scale=sigma_z * 0.35),
                ],
                dtype=float,
            )
        elif mount.wall in ("xmin", "xmax"):
            cam.C += np.array(
                [
                    np.random.normal(scale=min(0.025, mount.max_wall_offset / 3.0)),
                    np.random.normal(scale=sigma_xy),
                    np.random.normal(scale=sigma_z),
                ],
                dtype=float,
            )
        else:
            cam.C += np.array(
                [
                    np.random.normal(scale=sigma_xy),
                    np.random.normal(scale=min(0.025, mount.max_wall_offset / 3.0)),
                    np.random.normal(scale=sigma_z),
                ],
                dtype=float,
            )
        project_camera_to_mount(cam, room, mount)

    cam.yaw += np.random.normal(scale=sigma_yaw)
    cam.pitch += np.random.normal(scale=sigma_pitch)
    snap_roll(cam)


def optimise_layout(
    cams: list[Camera],
    room: Room,
    Ph: float,
    m: int,
    step: float,
    dmin: float,
    placement_mode: PlacementMode,
    mounts: Optional[dict[str, MountConstraint]],
    iters: int = 1200,
    show_progress: bool = True,
) -> tuple[list[Camera], Optional[dict[str, MountConstraint]]]:
    """Optimise the layout using stochastic hill climbing.

    The search starts from three seeds:

    - the current layout,
    - a perimeter-structured layout,
    - a random layout.

    It then repeatedly mutates the current best layout and keeps improvements.
    This is intentionally simple and robust rather than mathematically fancy.
    """
    base_mounts = clone_mounts(mounts)

    def make_current_candidate() -> tuple[list[Camera], Optional[dict[str, MountConstraint]]]:
        local_cams = [clone_camera(c) for c in cams]
        local_mounts = clone_mounts(base_mounts)
        apply_position_constraints(local_cams, room, placement_mode, local_mounts)
        return local_cams, local_mounts

    def make_perimeter_candidate() -> tuple[list[Camera], Optional[dict[str, MountConstraint]]]:
        local_cams = [clone_camera(c) for c in cams]
        local_mounts = clone_mounts(base_mounts)

        if placement_mode == PlacementMode.FREE:
            arrange_ring(local_cams, room, radius_ratio=0.9)
        elif placement_mode == PlacementMode.WALL_BAND:
            assert local_mounts is not None
            arrange_perimeter_on_walls(local_cams, room, local_mounts, wall_offset=0.05)
        else:
            assert local_mounts is not None
            arrange_on_brackets(local_cams, room, local_mounts)

        apply_position_constraints(local_cams, room, placement_mode, local_mounts)
        return local_cams, local_mounts

    def make_random_candidate() -> tuple[list[Camera], Optional[dict[str, MountConstraint]]]:
        local_mounts = clone_mounts(base_mounts)
        K, W, H = cams[0].K, cams[0].width, cams[0].height

        if placement_mode == PlacementMode.FREE or local_mounts is None:
            local_cams = [random_camera_in_room(c.name, K, W, H, room, Ph) for c in cams]
        else:
            if placement_mode == PlacementMode.WALL_BAND:
                for mount in local_mounts.values():
                    mount.wall = str(np.random.choice(VERTICAL_WALLS))
            local_cams = [
                random_camera_on_mount(c.name, K, W, H, room, Ph, local_mounts[c.name])
                for c in cams
            ]
            apply_position_constraints(local_cams, room, placement_mode, local_mounts)
        return local_cams, local_mounts

    starts = [make_current_candidate(), make_perimeter_candidate(), make_random_candidate()]
    scored = [
        (score_layout(start_cams, room, Ph, m, step, dmin, placement_mode, start_mounts), start_cams, start_mounts)
        for start_cams, start_mounts in starts
    ]
    best_score, best_cams, best_mounts = max(scored, key=lambda item: item[0])
    best_cams = [clone_camera(c) for c in best_cams]
    best_mounts = clone_mounts(best_mounts)

    sigma_xy = 0.35 * max(room.xmax - room.xmin, room.ymax - room.ymin) / 6.0
    sigma_z = 0.20
    sigma_yaw = 0.20
    sigma_pitch = 0.12
    stale = 0

    progress = tqdm(
        total=iters,
        desc="Optimising camera arrangement",
        unit="iter",
        leave=False,
        colour="green",
        disable=not show_progress,
    )
    try:
        for _ in range(iters):
            progress.update(1)

            trial_cams = [clone_camera(c) for c in best_cams]
            trial_mounts = clone_mounts(best_mounts)

            if (
                placement_mode == PlacementMode.WALL_BAND
                and trial_mounts is not None
                and np.random.rand() < 0.15
            ):
                idx = int(np.random.randint(len(trial_cams)))
                trial_mounts[trial_cams[idx].name].wall = str(np.random.choice(VERTICAL_WALLS))
                project_camera_to_mount(trial_cams[idx], room, trial_mounts[trial_cams[idx].name])

            n_mut = np.random.randint(1, min(4, len(trial_cams)) + 1)
            idxs = np.random.choice(len(trial_cams), size=n_mut, replace=False)
            for idx in idxs:
                mount = None if trial_mounts is None else trial_mounts[trial_cams[idx].name]
                jitter_one_camera(
                    trial_cams[idx],
                    room,
                    placement_mode,
                    mount,
                    sigma_xy,
                    sigma_z,
                    sigma_yaw,
                    sigma_pitch,
                )

            apply_position_constraints(trial_cams, room, placement_mode, trial_mounts)
            trial_score = score_layout(trial_cams, room, Ph, m, step, dmin, placement_mode, trial_mounts)

            if trial_score > best_score:
                best_score = trial_score
                best_cams = trial_cams
                best_mounts = trial_mounts
                sigma_xy *= 0.995
                sigma_z *= 0.995
                sigma_yaw *= 0.997
                sigma_pitch *= 0.997
                stale = 0
            else:
                stale += 1
                if stale > 150:
                    sigma_xy *= 1.04
                    sigma_z *= 1.03
                    sigma_yaw *= 1.02
                    sigma_pitch *= 1.02
                    stale = 0
    finally:
        progress.close()

    apply_position_constraints(best_cams, room, placement_mode, best_mounts)
    return [clone_camera(c) for c in best_cams], clone_mounts(best_mounts)


# -----------------------------------------------------------------------------
# TOML I/O
# -----------------------------------------------------------------------------


def load_cameras_from_toml(path: Path) -> list[Camera]:
    """Load camera intrinsics/extrinsics from a TOML file.

    Expected format
    ---------------
    Each top-level table other than ``[metadata]`` is treated as one camera and
    should contain at least:

    - ``matrix``      : 3x3 intrinsic matrix,
    - ``size``        : ``[width, height]`` (optional, default ``[1920, 1200]``),
    - ``rotation``    : Rodrigues vector of length 3, or flattened 3x3 matrix,
    - ``translation`` : world-to-camera translation vector.

    Notes
    -----
    The file stores extrinsics in the usual computer-vision form:

    ``Xc = R @ Xw + t``

    The internal representation used by this script stores the camera centre
    ``C`` instead, so this loader converts via ``C = -R.T @ t``.
    """
    with path.open("rb") as f:
        data = tomli.load(f)

    cams: list[Camera] = []
    for key, node in data.items():
        if key == "metadata":
            continue

        name = str(node.get("name", key))
        size = node.get("size", [1920.0, 1200.0])
        width, height = int(round(size[0])), int(round(size[1]))

        K = np.asarray(node["matrix"], dtype=float).reshape(3, 3)

        rot = node.get("rotation", [0.0, 0.0, 0.0])
        if len(rot) == 3:
            R = rodrigues_to_R(rot)
        elif len(rot) == 9:
            R = np.asarray(rot, dtype=float).reshape(3, 3)
        else:
            raise ValueError(f"Bad rotation for camera '{name}'")

        t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
        C = -R.T @ t
        yaw, pitch, roll = euler_zyx_from_R(R)

        cams.append(
            Camera(
                name=name,
                K=K,
                width=width,
                height=height,
                C=C,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
            )
        )

    return cams


def save_cameras_to_toml(path: Path, cams: list[Camera]) -> None:
    """Write the current camera set to a simple TOML file.

    This writer intentionally keeps the output minimal and deterministic. It
    preserves the camera pose and intrinsics but writes zero distortions and
    ``fisheye = false`` for every camera.
    """
    lines: list[str] = []

    for cam in cams:
        R = cam.R
        rvec = R_to_rodrigues(R)
        t = cam.t

        lines.append(f"[{cam.name}]")
        lines.append(f'name = "{cam.name}"')
        lines.append(f"size = [ {float(cam.width)}, {float(cam.height)} ]")

        K = cam.K
        lines.append(
            "matrix = [ [ "
            + ", ".join(f"{K[0, j]:.12g}" for j in range(3))
            + "], [ "
            + ", ".join(f"{K[1, j]:.12g}" for j in range(3))
            + "], [ "
            + ", ".join(f"{K[2, j]:.12g}" for j in range(3))
            + "] ]"
        )
        lines.append("distortions = [ 0.0, 0.0, 0.0, 0.0 ]")
        lines.append("rotation = [ " + ", ".join(f"{v:.12g}" for v in rvec) + " ]")
        lines.append("translation = [ " + ", ".join(f"{v:.12g}" for v in t) + " ]")
        lines.append("fisheye = false")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Debug helper
# -----------------------------------------------------------------------------


def debug_vis(cams: list[Camera], room: Room, Ph: float, step: float = 0.25) -> None:
    """Print a coarse visibility summary for the first few cameras."""
    _, _, XY = room.grid_xy(step)
    G = XY.shape[0]
    P0 = np.column_stack([XY, np.zeros(G, dtype=float)])
    P1 = np.column_stack([XY, np.full(G, Ph, dtype=float)])

    print(f"[dbg] grid cells: {G}")
    for cam in cams[:3]:
        uv0, z0 = cam.project(P0)
        uv1, z1 = cam.project(P1)

        in_front0 = z0 > cam.near
        in_front1 = z1 > cam.near
        in_img0 = (uv0[:, 0] >= 0.0) & (uv0[:, 0] < cam.width) & (uv0[:, 1] >= 0.0) & (uv0[:, 1] < cam.height)
        in_img1 = (uv1[:, 0] >= 0.0) & (uv1[:, 0] < cam.width) & (uv1[:, 1] >= 0.0) & (uv1[:, 1] < cam.height)

        print(
            f"[cam {cam.name}] z>near (floor/top): "
            f"{in_front0.mean():.3f} / {in_front1.mean():.3f} | "
            f"in_img: {in_img0.mean():.3f} / {in_img1.mean():.3f}"
        )
        print(f"          forward ≈ {cam.R.T @ np.array([0.0, 0.0, 1.0], dtype=float)}")


# -----------------------------------------------------------------------------
# Application / visualisation
# -----------------------------------------------------------------------------


class App:
    """Owns the camera state, optimisation settings, and Matplotlib views."""

    def __init__(
        self,
        cams: list[Camera],
        room: Room,
        m: int,
        Ph: float,
        step: float,
        dmin: float,
    ) -> None:
        self.cams = cams
        self.room = room
        self.m = m
        self.Ph = Ph
        self.step = step
        self.dmin = dmin

        self.show_all_camera_region = False
        self.placement_mode = PlacementMode.FREE

        self.max_wall_offset = 0.15
        self.mount_z_range = (1.5, max(1.5, room.zmax - 0.1))
        self.placeholder_bracket_half_range = (0.05, 0.15, 0.15)
        self.mounts: Optional[dict[str, MountConstraint]] = None

        self.fig = plt.figure("Camera Placement Optimiser", constrained_layout=False, figsize=(12, 7))
        gs = self.fig.add_gridspec(1, 3, width_ratios=[2.0, 1.0, 0.05], wspace=0.28)
        self.ax3d = self.fig.add_subplot(gs[0, 0], projection="3d")
        self.ax2d = self.fig.add_subplot(gs[0, 1])
        self.cax = self.fig.add_subplot(gs[0, 2])
        self.cbar = None

        self.redraw_all()

    @property
    def current_mode_label(self) -> str:
        """Current placement-mode label used in the plot title."""
        return self.placement_mode.value

    def set_placement_mode(self, mode: PlacementMode) -> None:
        """Switch placement mode and rebuild/reapply constraints."""
        self.placement_mode = mode

        if mode == PlacementMode.FREE:
            self.mounts = None
            clamp_all_cameras_to_room(self.cams, self.room)
        else:
            self.mounts = build_mounts_for_mode(
                self.cams,
                self.room,
                self.Ph,
                mode,
                max_wall_offset=self.max_wall_offset,
                z_range=self.mount_z_range,
                bracket_half_range=self.placeholder_bracket_half_range,
            )
            apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)

        self.redraw_all()

    def draw_room_box(self) -> None:
        """Draw the room wireframe."""
        r = self.room
        xs = [r.xmin, r.xmax]
        ys = [r.ymin, r.ymax]
        zs = [r.zmin, r.zmax]

        for x in xs:
            for y in ys:
                self.ax3d.plot([x, x], [y, y], [zs[0], zs[1]], linestyle=":", linewidth=1.0, alpha=0.5)

        for z in zs:
            self.ax3d.plot([xs[0], xs[1]], [ys[0], ys[0]], [z, z], linestyle=":", linewidth=1.0, alpha=0.5)
            self.ax3d.plot([xs[0], xs[1]], [ys[1], ys[1]], [z, z], linestyle=":", linewidth=1.0, alpha=0.5)
            self.ax3d.plot([xs[0], xs[0]], [ys[0], ys[1]], [z, z], linestyle=":", linewidth=1.0, alpha=0.5)
            self.ax3d.plot([xs[1], xs[1]], [ys[0], ys[1]], [z, z], linestyle=":", linewidth=1.0, alpha=0.5)

        self.ax3d.set_xlim(r.xmin, r.xmax)
        self.ax3d.set_ylim(r.ymin, r.ymax)
        self.ax3d.set_zlim(r.zmin, r.zmax)
        self.ax3d.set_xlabel("X")
        self.ax3d.set_ylabel("Y")
        self.ax3d.set_zlabel("Z")

    def draw_mount_guides(self) -> None:
        """Draw bracket anchors, if present."""
        if self.mounts is None:
            return

        for cam in self.cams:
            mount = self.mounts.get(cam.name)
            if mount is None or mount.bracket is None:
                continue
            anchor = mount.bracket.anchor
            self.ax3d.scatter([anchor[0]], [anchor[1]], [anchor[2]], marker="x", s=50, c="red", depthshade=False)

    def draw_camera(self, cam: Camera, color: str = "C0") -> None:
        """Draw a camera centre and a translucent frustum."""
        C, near = cam.frustum_corners_world(depth=cam.near)
        _, far = cam.frustum_corners_world(depth=cam.far)

        faces = [
            [near[0], near[1], near[2], near[3]],
            [far[0], far[1], far[2], far[3]],
            [near[0], near[1], far[1], far[0]],
            [near[1], near[2], far[2], far[1]],
            [near[2], near[3], far[3], far[2]],
            [near[3], near[0], far[0], far[3]],
        ]
        coll = Poly3DCollection(
            faces,
            facecolors=to_rgba(color, 0.03),
            edgecolors=to_rgba(color, 0.10),
            linewidths=0.6,
            antialiased=True,
        )
        self.ax3d.add_collection3d(coll)

        for p in near:
            self.ax3d.plot([C[0], p[0]], [C[1], p[1]], [C[2], p[2]], color=color, linewidth=1.0, alpha=0.85)

        self.ax3d.scatter([C[0]], [C[1]], [C[2]], color=color, s=18, depthshade=False)
        self.ax3d.text(C[0], C[1], C[2], cam.name, fontsize=8, color=color)

    def on_randomize(self) -> None:
        """Replace the current layout with a fresh random sample."""
        K, W, H = self.cams[0].K, self.cams[0].width, self.cams[0].height

        if self.placement_mode == PlacementMode.FREE:
            self.cams = [random_camera_in_room(c.name, K, W, H, self.room, self.Ph) for c in self.cams]
            self.mounts = None
        else:
            if self.placement_mode == PlacementMode.WALL_BAND:
                self.mounts = {
                    c.name: MountConstraint(
                        wall=str(np.random.choice(VERTICAL_WALLS)),
                        max_wall_offset=self.max_wall_offset,
                        z_range=self.mount_z_range,
                        bracket=None,
                    )
                    for c in self.cams
                }
            else:
                self.mounts = build_mounts_for_mode(
                    self.cams,
                    self.room,
                    self.Ph,
                    self.placement_mode,
                    max_wall_offset=self.max_wall_offset,
                    z_range=self.mount_z_range,
                    bracket_half_range=self.placeholder_bracket_half_range,
                )

            assert self.mounts is not None
            self.cams = [
                random_camera_on_mount(c.name, K, W, H, self.room, self.Ph, self.mounts[c.name])
                for c in self.cams
            ]
            apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)

        self.redraw_all()

    def on_arrange_perimeter(self) -> None:
        """Arrange cameras in a simple structured perimeter layout."""
        if self.placement_mode == PlacementMode.FREE:
            arrange_ring(self.cams, self.room, radius_ratio=0.9)
            clamp_all_cameras_to_room(self.cams, self.room)
        elif self.placement_mode == PlacementMode.WALL_BAND:
            if self.mounts is None:
                self.mounts = build_mounts_for_mode(
                    self.cams,
                    self.room,
                    self.Ph,
                    self.placement_mode,
                    max_wall_offset=self.max_wall_offset,
                    z_range=self.mount_z_range,
                    bracket_half_range=self.placeholder_bracket_half_range,
                )
            assert self.mounts is not None
            arrange_perimeter_on_walls(self.cams, self.room, self.mounts, wall_offset=0.05)
            apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)
        else:
            if self.mounts is None:
                self.mounts = build_mounts_for_mode(
                    self.cams,
                    self.room,
                    self.Ph,
                    self.placement_mode,
                    max_wall_offset=self.max_wall_offset,
                    z_range=self.mount_z_range,
                    bracket_half_range=self.placeholder_bracket_half_range,
                )
            assert self.mounts is not None
            arrange_on_brackets(self.cams, self.room, self.mounts)
            apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)

        self.redraw_all()

    def on_aim_center(self) -> None:
        """Aim all cameras at the centre of the target prism."""
        aim_all_at_mid_prism(self.cams, self.room, self.Ph)
        apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)
        self.redraw_all()

    def on_enforce_baseline(self) -> None:
        """Run the projected baseline-separation pass."""
        enforce_baseline(self.cams, self.dmin, self.room, self.placement_mode, self.mounts)
        apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)
        self.redraw_all()

    def on_optimize(self) -> None:
        """Run the stochastic layout optimiser."""
        self.cams, self.mounts = optimise_layout(
            self.cams,
            self.room,
            self.Ph,
            self.m,
            self.step,
            self.dmin,
            self.placement_mode,
            self.mounts,
            iters=1200,
        )
        apply_position_constraints(self.cams, self.room, self.placement_mode, self.mounts)
        self.redraw_all()

    def on_save(self) -> None:
        """Save the current cameras to ``optimized_cameras.toml``."""
        out = Path("optimized_cameras.toml")
        save_cameras_to_toml(out, self.cams)
        print(f"Saved {out.resolve()}")

    def redraw_all(self) -> None:
        """Redraw both plots from the current camera/layout state.

        The colourbar lives on ``self.cax``, which is a dedicated axes created
        from the figure's GridSpec. Repeatedly calling ``Colorbar.remove()`` on
        a colourbar attached to a manually managed axes can be brittle across
        Matplotlib versions because it may try to remove the underlying axes
        from the figure entirely. Here we keep ``self.cax`` alive and simply
        clear/repopulate it on every redraw.
        """
        self.ax3d.cla()
        self.ax2d.cla()
        self.cax.cla()
        self.cbar = None

        self.draw_room_box()
        self.draw_mount_guides()

        colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["k"] * len(self.cams))
        for cam, color in zip(self.cams, colors):
            self.draw_camera(cam, color=color)

        self.ax3d.set_title(
            f"{len(self.cams)} cams | mode={self.current_mode_label} | "
            f"m={self.m} | P_h={self.Ph:.2f} m | step={self.step:.2f} m"
        )

        Xg, Yg, XY = self.room.grid_xy(self.step)
        counts, _ = coverage_mask(self.cams, XY, self.Ph, self.m)
        cnt_grid = counts.reshape(Xg.shape)

        im = self.ax2d.imshow(
            cnt_grid,
            origin="lower",
            extent=[self.room.xmin, self.room.xmax, self.room.ymin, self.room.ymax],
            cmap=cm.viridis,
            interpolation="nearest",
            aspect="equal",
        )
        self.cbar = self.fig.colorbar(im, cax=self.cax)
        self.cbar.set_label("# visible cameras")

        self.ax2d.set_xlim(self.room.xmin, self.room.xmax)
        self.ax2d.set_ylim(self.room.ymin, self.room.ymax)
        self.ax2d.set_xlabel("X (m)")
        self.ax2d.set_ylabel("Y (m)")
        self.ax2d.set_title("Floor coverage of the vertical prism z ∈ [0, P_h]")

        if np.max(cnt_grid) >= self.m:
            self.ax2d.contour(Xg, Yg, cnt_grid, levels=[self.m - 0.5], colors="white", linewidths=1.5)
        if self.show_all_camera_region and np.max(cnt_grid) >= len(self.cams):
            self.ax2d.contour(
                Xg,
                Yg,
                cnt_grid,
                levels=[len(self.cams) - 0.5],
                colors="red",
                linewidths=1.2,
            )

        self.fig.canvas.draw_idle()


class TkControlPanel:
    """Simple Tk control panel.

    Sliders were intentionally removed. ``ttk.Scale`` always works in floating
    point and synchronising it cleanly with integer fields plus separate entry
    boxes is more fragile than it is worth here. Direct entry fields make the
    state explicit and deterministic.
    """

    MODE_LABELS: dict[str, PlacementMode] = {
        "Free": PlacementMode.FREE,
        "Wall-mounted (15 cm band)": PlacementMode.WALL_BAND,
        "Bracket-mounted (placeholder)": PlacementMode.BRACKETS,
    }

    def __init__(self, app: App) -> None:
        self.app = app
        self.root = tk.Tk()
        self.root.title("Camera Optimiser Controls")

        frame = ttk.Frame(self.root, padding=8)
        frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)

        row = 0

        ttk.Label(frame, text="Placement mode", width=24).grid(row=row, column=0, sticky="w")
        self.mode_box = ttk.Combobox(
            frame,
            values=list(self.MODE_LABELS.keys()),
            state="readonly",
            width=30,
        )
        self.mode_box.grid(row=row, column=1, sticky="ew", padx=6)
        # Reflect the application's current mode in the combobox without
        # forcing an immediate redraw during control-panel construction.
        current_label = next(
            label for label, mode in self.MODE_LABELS.items() if mode == self.app.placement_mode
        )
        self.mode_box.set(current_label)
        self.mode_box.bind("<<ComboboxSelected>>", self._set_mode)

        row += 1
        self.entry_m = self._add_entry(frame, row, "m (cams)", str(self.app.m))
        row += 1
        self.entry_Ph = self._add_entry(frame, row, "P_h (m)", f"{self.app.Ph}")
        row += 1
        self.entry_step = self._add_entry(frame, row, "grid step (m)", f"{self.app.step}")
        row += 1
        self.entry_dmin = self._add_entry(frame, row, "d_min (m)", f"{self.app.dmin}")
        row += 1
        self.entry_near = self._add_entry(frame, row, "near (m)", f"{self.app.cams[0].near}")
        row += 1
        self.entry_far = self._add_entry(frame, row, "far (m)", f"{self.app.cams[0].far}")

        row += 1
        ttk.Button(frame, text="Apply parameters", command=self._apply_parameters).grid(
            row=row,
            column=0,
            columnspan=2,
            pady=(8, 0),
            sticky="ew",
        )

        row += 1
        self.show_all_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame,
            text="Show all-camera region",
            variable=self.show_all_var,
            command=self._toggle_all,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))

        row += 1
        button_frame = ttk.Frame(frame)
        button_frame.grid(row=row, column=0, columnspan=2, pady=(8, 0), sticky="ew")

        ttk.Button(button_frame, text="Optimise", command=self.app.on_optimize).grid(row=0, column=0, padx=2)
        ttk.Button(button_frame, text="Randomise", command=self.app.on_randomize).grid(row=0, column=1, padx=2)
        ttk.Button(button_frame, text="Save TOML", command=self.app.on_save).grid(row=0, column=2, padx=2)
        ttk.Button(button_frame, text="Arrange perimeter", command=self.app.on_arrange_perimeter).grid(
            row=1, column=0, padx=2, pady=(6, 0)
        )
        ttk.Button(button_frame, text="Aim to centre", command=self.app.on_aim_center).grid(
            row=1, column=1, padx=2, pady=(6, 0)
        )
        ttk.Button(button_frame, text="Enforce baseline", command=self.app.on_enforce_baseline).grid(
            row=1, column=2, padx=2, pady=(6, 0)
        )

    @staticmethod
    def _add_entry(parent: ttk.Frame, row: int, label: str, value: str) -> ttk.Entry:
        """Create one labelled text entry."""
        ttk.Label(parent, text=label, width=24).grid(row=row, column=0, sticky="w")
        entry = ttk.Entry(parent, width=18)
        entry.insert(0, value)
        entry.grid(row=row, column=1, sticky="ew", padx=6)
        return entry

    def _set_mode(self, _event: object | None = None) -> None:
        """Handle placement-mode combobox changes."""
        label = self.mode_box.get()
        self.app.set_placement_mode(self.MODE_LABELS[label])

    def _apply_parameters(self) -> None:
        """Validate numeric entries, apply them, then redraw."""
        try:
            m = int(self.entry_m.get())
            Ph = float(self.entry_Ph.get())
            step = float(self.entry_step.get())
            dmin = float(self.entry_dmin.get())
            near = float(self.entry_near.get())
            far = float(self.entry_far.get())
        except ValueError as exc:
            print(f"[warn] Invalid parameter: {exc}")
            return

        if not (1 <= m <= len(self.app.cams)):
            print(f"[warn] m must be between 1 and {len(self.app.cams)}")
            return
        if step <= 0.0:
            print("[warn] grid step must be > 0")
            return
        if near <= 0.0:
            print("[warn] near must be > 0")
            return
        if far <= near:
            print("[warn] far must be > near")
            return
        if dmin < 0.0:
            print("[warn] d_min must be >= 0")
            return

        self.app.m = m
        self.app.Ph = Ph
        self.app.step = step
        self.app.dmin = dmin
        for cam in self.app.cams:
            cam.near = near
            cam.far = far

        self.app.redraw_all()

    def _toggle_all(self) -> None:
        """Toggle display of the region seen by all cameras."""
        self.app.show_all_camera_region = bool(self.show_all_var.get())
        self.app.redraw_all()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments, create the GUI, and start the app."""
    parser = argparse.ArgumentParser(description="Interactive camera placement optimiser")
    parser.add_argument("--camera", "--cameras",dest="camera_config",type=Path,default=None,help="Path to a camera config (.toml) or a Vicon calibration file (.xcp)")
    parser.add_argument("--num-cams", type=int, default=8, help="Number of random cameras if no TOML is given")
    parser.add_argument("--room", type=float, nargs=6, default=[-3, 3, -3, 3, 0, 3], help="xmin xmax ymin ymax zmin zmax")
    parser.add_argument("--m", type=int, default=3, help="Required number of visible cameras per covered cell")
    parser.add_argument("--Ph", type=float, default=2.0, help="Height of the target vertical prism")
    parser.add_argument("--step", type=float, default=0.25, help="Floor-grid spacing in metres")
    parser.add_argument("--baseline", type=float, default=0.8, help="Minimum preferred baseline between cameras")
    parser.add_argument("--focal", type=float, default=2000.0, help="Default focal length in pixels")
    parser.add_argument("--size", type=int, nargs=2, default=[1920, 1200], help="Default image size: width height")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when generating layouts")
    parser.add_argument("--debug", action="store_true", help="Print debug visibility statistics on startup")
    args = parser.parse_args()

    np.random.seed(args.seed)

    room = Room(*args.room)

    if args.camera_config is not None:
        camera_path = Path(args.camera_config)

        if not camera_path.exists():
            raise FileNotFoundError(f"Camera file does not exist: {camera_path}")

        suffix = camera_path.suffix.lower()

        if suffix == ".toml":
            cams = load_cameras_from_toml(camera_path)
            print(f"Loaded {len(cams)} cameras from TOML: {camera_path}")

        elif suffix == ".xcp":
            generated_toml = calibrate_cams_all(camera_path)
            cams = load_cameras_from_toml(generated_toml)
            print(f"Loaded {len(cams)} cameras from converted XCP: {generated_toml}")

        else:
            raise ValueError(
                f"Unsupported camera file type: {camera_path.suffix}. "
                "Expected .toml or .xcp"
            )

    else:
        K, W, H = default_intrinsics(args.size[0], args.size[1], args.focal)
        cams = [random_camera_in_room(f"cam{i+1}", K, W, H, room, args.Ph) for i in range(args.num_cams)]
        aim_all_at_mid_prism(cams, room, args.Ph)

    for cam in cams:
        cam.near = 0.5
        cam.far = 15.0

    if args.debug:
        debug_vis(cams, room, args.Ph, step=0.25)

    app = App(cams, room, m=args.m, Ph=args.Ph, step=args.step, dmin=args.baseline)

    try:
        _panel = TkControlPanel(app)
    except Exception as exc:
        print(f"[warn] Tk control panel not available: {exc}")

    plt.show()


if __name__ == "__main__":
    main()
