import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import math
Vec3 = np.ndarray
Mat3 = np.ndarray

def world_to_camera_persp(r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert extrinsics between world-centred and OpenCV-style camera-centred form.

    If a calibration uses:
        Qc = R @ Q + T

    then the inverse camera pose form used by the optimizer TOML is obtained via:
        R' = R.T
        t' = -R' @ T

    Parameters
    ----------
    r : np.ndarray
        3x3 rotation matrix.
    t : np.ndarray
        3-vector translation.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Converted rotation matrix and translation vector.
    """
    r = np.asarray(r, dtype=float).reshape(3, 3).T
    t = -r @ np.asarray(t, dtype=float).reshape(3)
    return r, t

def quat2mat(quat: np.ndarray, scalar_idx: int = 3) -> np.ndarray:
    """
    Convert a quaternion to a 3x3 rotation matrix.

    Parameters
    ----------
    quat : np.ndarray
        Quaternion values.
    scalar_idx : int, default=3
        Index of the scalar component.
        Vicon XCP orientation uses scalar_idx=3 for [x, y, z, w].

    Returns
    -------
    np.ndarray
        3x3 rotation matrix.
    """
    q = np.asarray(quat, dtype=float).reshape(4)

    if scalar_idx == 0:
        w, qx, qy, qz = q
    elif scalar_idx == 3:
        qx, qy, qz, w = q
    else:
        raise ValueError("scalar_idx must be 0 or 3")

    # Normalise to avoid garbage if the quaternion is slightly off unit norm.
    n = np.linalg.norm([w, qx, qy, qz])
    if n < 1e-12:
        raise ValueError("Quaternion has near-zero norm")
    w, qx, qy, qz = (np.array([w, qx, qy, qz], dtype=float) / n)

    r11 = 1 - 2 * (qy**2 + qz**2)
    r12 = 2 * (qx * qy - qz * w)
    r13 = 2 * (qx * qz + qy * w)

    r21 = 2 * (qx * qy + qz * w)
    r22 = 1 - 2 * (qx**2 + qz**2)
    r23 = 2 * (qy * qz - qx * w)

    r31 = 2 * (qx * qz - qy * w)
    r32 = 2 * (qy * qz + qx * w)
    r33 = 1 - 2 * (qx**2 + qy**2)

    return np.array(
        [[r11, r12, r13],
         [r21, r22, r23],
         [r31, r32, r33]],
        dtype=float,
    ).T

def R_to_rodrigues(R: Mat3) -> Vec3:
    """Convert a rotation matrix to a Rodrigues axis-angle vector."""
    trace = float(np.trace(R))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    theta = math.acos(cos_theta)

    if theta < 1e-12:
        return np.zeros(3, dtype=float)

    denom = 2.0 * math.sin(theta)
    rx = (R[2, 1] - R[1, 2]) / denom
    ry = (R[0, 2] - R[2, 0]) / denom
    rz = (R[1, 0] - R[0, 1]) / denom
    return theta * np.array([rx, ry, rz], dtype=float)

def natural_sort_key(value: str):
    """
    Natural sort key for camera names like cam1, cam2, cam10.
    """
    text = str(value)
    return [int(chunk) if chunk.isdigit() else chunk.lower() for chunk in re.split(r"(\d+)", text)]


def _is_video_camera(cam_elem: ET.Element) -> bool:
    """
    Heuristic filter for XCP camera entries that represent video cameras.

    The original script hard-coded a Blackfly model string. That is too brittle.
    This version accepts entries whose TYPE contains 'Video' or 'video'.
    """
    cam_type = cam_elem.attrib.get("TYPE", "")
    return "video" in cam_type.lower()

def read_vicon_xcp(xcp_path: Path):
    """
    Read a Vicon .xcp calibration file and extract camera parameters.

    Parameters
    ----------
    xcp_path : Path
        Path to the Vicon XCP file.

    Returns
    -------
    tuple
        ret, C, S, D, K, R, T where:
        - ret: list[float], per-camera world error in mm
        - C: list[str], camera names
        - S: list[list[float]], image sizes [width, height]
        - D: list[np.ndarray], distortion vectors [k1, k2, p1, p2]
        - K: list[np.ndarray], 3x3 intrinsics
        - R: list[np.ndarray], 3x3 rotation matrices
        - T: list[np.ndarray], 3-vectors in metres
    """
    xcp_path = Path(xcp_path)
    root = ET.parse(xcp_path).getroot()

    records = []

    for cam_elem in root.findall("Camera"):
        if not _is_video_camera(cam_elem):
            continue

        keyframe = cam_elem.find("KeyFrames/KeyFrame")
        if keyframe is None:
            continue

        device_id = cam_elem.attrib.get("DEVICEID")
        sensor_size = cam_elem.attrib.get("SENSOR_SIZE")
        principal_point = keyframe.attrib.get("PRINCIPAL_POINT")
        focal_length = keyframe.attrib.get("FOCAL_LENGTH")
        orientation = keyframe.attrib.get("ORIENTATION")
        position = keyframe.attrib.get("POSITION")

        # Skip incomplete camera entries.
        if not all([device_id, sensor_size, principal_point, focal_length, orientation, position]):
            continue

        size = [float(v) for v in sensor_size.split()]
        world_error = float(keyframe.attrib.get("WORLD_ERROR", 0.0))

        # Distortion
        if keyframe.attrib.get("VICON_RADIAL2"):
            dist_vals = keyframe.attrib["VICON_RADIAL2"].split()[3:5]
        else:
            dist_vals = keyframe.attrib.get("VICON_RADIAL", "").split()[:2]

        if len(dist_vals) < 2:
            dist_vals = ["0.0", "0.0"]

        distortion = np.array([float(dist_vals[0]), float(dist_vals[1]), 0.0, 0.0], dtype=float)

        # Intrinsics
        fu = float(focal_length)
        pixel_aspect_ratio = float(cam_elem.attrib.get("PIXEL_ASPECT_RATIO", 1.0))
        fv = fu / pixel_aspect_ratio
        cu, cv = [float(v) for v in principal_point.split()]

        intrinsic = np.array(
            [[fu, 0.0, cu],
             [0.0, fv, cv],
             [0.0, 0.0, 1.0]],
            dtype=float,
        )

        # Extrinsics from XCP
        quat = [float(v) for v in orientation.split()]
        rot_world = quat2mat(quat, scalar_idx=3)

        # XCP translation is typically in mm; convert to metres.
        trans_world = np.array([float(v) for v in position.split()], dtype=float) / 1000.0

        records.append(
            {
                "name": device_id,
                "ret": world_error,
                "size": size,
                "dist": distortion,
                "K": intrinsic,
                "R": rot_world,
                "T": trans_world,
            }
        )

    if not records:
        raise ValueError(f"No usable video cameras were found in XCP file: {xcp_path}")

    records.sort(key=lambda rec: natural_sort_key(rec["name"]))

    ret = [rec["ret"] for rec in records]
    C = [rec["name"] for rec in records]
    S = [rec["size"] for rec in records]
    D = [rec["dist"] for rec in records]
    K = [rec["K"] for rec in records]
    R = [rec["R"] for rec in records]
    T = [rec["T"] for rec in records]

    return ret, C, S, D, K, R, T


def calib_vicon_fun(xcp_path: Path):
    """
    Convert a Vicon XCP file into the camera optimizer TOML parameter format.

    Returns
    -------
    tuple
        ret, C, S, D, K, R, T
        where R is converted to Rodrigues vectors and T is expressed in metres.
    """
    ret, C, S, D, K, R, T = read_vicon_xcp(xcp_path)

    converted = [world_to_camera_persp(r, t) for r, t in zip(R, T)]
    R = [pair[0] for pair in converted]
    T = [pair[1] for pair in converted]

    # Use the optimizer's existing Rodrigues helper instead of OpenCV.
    R = [R_to_rodrigues(r) for r in R]
    T = np.asarray(T, dtype=float)

    return ret, C, S, D, K, R, T


def toml_write(calib_path: Path, C, S, D, K, R, T) -> None:
    """
    Write converted calibration parameters to TOML in the format expected by the optimizer.
    """
    calib_path = Path(calib_path)
    calib_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    for idx in range(len(C)):
        lines.append(f"[{C[idx]}]")
        lines.append(f'name = "{C[idx]}"')
        lines.append(f"size = [ {float(S[idx][0])}, {float(S[idx][1])} ]")

        kk = np.asarray(K[idx], dtype=float)
        lines.append(
            "matrix = [ "
            f"[ {kk[0,0]:.12g}, {kk[0,1]:.12g}, {kk[0,2]:.12g} ], "
            f"[ {kk[1,0]:.12g}, {kk[1,1]:.12g}, {kk[1,2]:.12g} ], "
            f"[ {kk[2,0]:.12g}, {kk[2,1]:.12g}, {kk[2,2]:.12g} ] "
            "]"
        )

        dd = np.asarray(D[idx], dtype=float).reshape(-1)
        lines.append(
            f"distortions = [ {dd[0]:.12g}, {dd[1]:.12g}, {dd[2]:.12g}, {dd[3]:.12g} ]"
        )

        rr = np.asarray(R[idx], dtype=float).reshape(3)
        lines.append(f"rotation = [ {rr[0]:.12g}, {rr[1]:.12g}, {rr[2]:.12g} ]")

        tt = np.asarray(T[idx], dtype=float).reshape(3)
        lines.append(f"translation = [ {tt[0]:.12g}, {tt[1]:.12g}, {tt[2]:.12g} ]")

        lines.append("fisheye = false")
        lines.append("")

    lines.append("[metadata]")
    lines.append("adjusted = false")
    lines.append("error = 0.0")

    calib_path.write_text("\n".join(lines), encoding="utf-8")


def calibrate_cams_all(xcp_path: Path, output_toml_path: Path | None = None) -> Path:
    """
    Convert a Vicon XCP file into a TOML file for the camera optimizer.

    Parameters
    ----------
    xcp_path : Path
        Input Vicon .xcp file.
    output_toml_path : Path | None
        Optional output path. If omitted, the TOML is written to:
            ./camera_configs/<xcp stem>.toml

    Returns
    -------
    Path
        Path to the written TOML file.
    """
    xcp_path = Path(xcp_path)

    if xcp_path.suffix.lower() != ".xcp":
        raise ValueError(f"Expected a .xcp file, got: {xcp_path}")

    if output_toml_path is None:
        output_toml_path = Path("./camera_configs") / f"{xcp_path.stem}.toml"
    else:
        output_toml_path = Path(output_toml_path)

    ret, C, S, D, K, R, T = calib_vicon_fun(xcp_path)
    toml_write(output_toml_path, C, S, D, K, R, T)

    print(f"Converted Vicon XCP -> TOML")
    print(f"  input : {xcp_path}")
    print(f"  output: {output_toml_path}")
    print(f"  cameras: {len(C)}")
    if len(ret) > 0:
        print(f"  mean WORLD_ERROR: {float(np.mean(ret)):.4f} mm")

    return output_toml_path