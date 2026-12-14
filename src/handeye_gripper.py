"""Stage 1 of Lab 3: calibrate T_6_G (flange->cup tip) and T_G_C (gripper->camera)"""


import os

import cv2
import json
import numpy as np

import aruco_artifact_detector
import pnp_probe
import robot
from lab_config import (GRIPPER_CALIBRATION_NAME, TABLE_Z_MM, TOOL_OFFSET_MM,
                        data_path)
from motion import flange_pose_base
from reporting import banner, field, heading, progress
from ui_display import (WINDOW, draw_artifact_axes, load_camera_intrinsics,
                        load_calibration_results, open_camera, show_frame)
from vision import project_base_to_uv


OUT_FILE = data_path(GRIPPER_CALIBRATION_NAME)
CAPTURE_LOG = data_path('capture_log.json')


def _log_capture(entry):
    """Append one CAPTURE 1 measurement to ../data/capture_log.json."""

    try:
        with open(CAPTURE_LOG) as f:
            log = json.load(f)
    except (OSError, ValueError):
        log = []
    log.append(entry)
    with open(CAPTURE_LOG, 'w') as f:
        json.dump(log, f, indent=1)

TOP_MARKER_ID = 0        # the flat face this marker sits on is the artifact's top face
MIN_TOUCHES = 3          # the consistency check needs several touches; about 6 is a good number
CONSISTENCY_WARN_MM = 5.0  # per-touch d spread above this means the touches disagree
GRAZE_COS = 0.5          # |n.z| below this (touch >60 deg from the face normal) is ill-conditioned
CAPTURE_AGREE_WARN_MM = 10.0  # CAPTURE 1 repeats disagreeing more: one is a bad PnP solution
INPLANE_WARN_MM = 20.0   # contacts farther than this from the face centre: CAPTURE 1 is suspect
MIN_CAPTURE_MARKERS = 2  # PnP with fewer markers is ill-conditioned (tilt comes
                         # from foreshortening alone) - refuse such captures
MEDOID_TIE_MM = 5.0      # captures this close in total disagreement are tied;
                         # the tiebreaker prefers the most markers seen

KEY_CAPTURE = ord(' ')
KEY_SAVE = 27            # ESC


def top_face_centre(marker_world, marker_id=TOP_MARKER_ID):
    """Centre of the artifact's top face: centroid of the face marker's corners (m)."""
    return marker_world[marker_id].mean(axis=0)


def artifact_pose_in_base(q_rad, zeta, T_6_C, T_C_W):
    """
    Returns the estimated position of the artifact W in the base frame 0 (ie. T_0_W)
    Function arguments :
    q_rad : Robot joint configuration at the time of capture, in radians
    zeta  : DH parameters, calibrated in Lab 2.
    T_6_C : Flange -> Camera transform from Lab 2's calibration chain. 
    T_C_W : Camera -> ArUCo Artifact transform for each (accepted) frame.
    
    Hint: You wrote the forward kinematics stub in Lab 1. Where does that function live?
    
    *Implement the math and comment out / delete the raise statement below
    """

    raise NotImplementedError(
        "Task 1, step 6.1(c): return the artifact pose in the base frame. "
        "One chain and one line: forward kinematics at the joint readings, "
        "then Laboratory 2's T_6_C, then the detection's T_C_W.")


def top_face_plane(T_0_W, marker_world, marker_id=TOP_MARKER_ID):
    """The top face as a PLANE in the base frame: (n, p_face), both (m)."""

    corners_W = marker_world[marker_id]
    p_face_W = corners_W.mean(axis=0)   # [0, 0, 0]: frame W's origin is the face centre
    d1 = corners_W[2] - corners_W[0]
    d2 = corners_W[3] - corners_W[1]
    n_W = np.cross(d1, d2)
    n_W /= np.linalg.norm(n_W)
    # n's sign is arbitrary: the touch solve uses the plane equation n.x = n.p_face
    # and the graze check uses |n.z|, both invariant to flipping n.
    R, t = T_0_W[:3, :3], T_0_W[:3, 3]
    return R @ n_W, R @ p_face_W + t


def touch_d_estimate(T_0_6, n, p_face):
    """One touch on the top face -> (d_i, n_z): solve n.(t + d z) = n.p_face for d."""

    z = T_0_6[:3, :3] @ np.array([0.0, 0.0, 1.0])
    n_z = float(n @ z)
    d = float(n @ (p_face - T_0_6[:3, 3])) / n_z
    return d, n_z


def wrist_tilt_deg(T_0_6):
    """Angle between the cup axis (flange +z) and base -z, i.e. 0 = vertical."""
    flange_z = T_0_6[:3, :3] @ np.array([0.0, 0.0, 1.0])
    return float(np.degrees(np.arccos(np.clip(-flange_z[2], -1.0, 1.0))))


def _show_frozen(frame, status_line, info_lines, hint, marks, axes=None):
    """Show one FROZEN frame with the same overlay style as show_frame."""

    img = frame.copy()
    if axes is not None:
        draw_artifact_axes(img, *axes)
    h, w = img.shape[:2]
    for u, v, lbl, colr in marks:
        u, v = float(u), float(v)
        if not (np.isfinite(u) and np.isfinite(v)):
            continue        # a point on the camera plane projects to junk
        # Clip before drawing: a mark near the camera plane projects far
        # outside the frame, and an unclipped coordinate crashes drawMarker.
        p = (int(round(np.clip(u, -1e4, w + 1e4))),
             int(round(np.clip(v, -1e4, h + 1e4))))
        cv2.drawMarker(img, p, colr, cv2.MARKER_TILTED_CROSS, 18, 3)
        cv2.putText(img, lbl, (p[0] + 10, p[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colr, 2)
    bar_h = 90 + len(info_lines) * 28
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], bar_h), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    lines = [status_line, hint]
    for i, ln in enumerate(lines):
        cc = (0, 200, 255) if i == 0 else (200, 200, 200)
        cv2.putText(img, ln, (10, 28 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cc, 2)
    for j, ln in enumerate(info_lines):
        cv2.putText(img, ln, (10, 28 + 2 * 28 + j * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(0) & 0xFF


def capture_artifact_pose(arm, cap, detector, zeta, T_6_C, p_top_W):
    """CAPTURE 1: camera looks at the stationary artifact -> (T_0_W, capture).

    Several captures ([SPACE] each; move the wrist between views). The kept
    result is the capture whose top-face-centre claim agrees best with the
    others: one near-planar view can PnP to a wrong pose at tiny
    reprojection.
    """

    caps = []          # accepted captures: {'T_0_W', 'capture', 'p_claim'}
    T_0_W = None       # capture awaiting confirmation
    capture = None
    frame_cap = None
    while True:
        try:
            q_rad = robot.read_joints_rad(arm)
        except Exception as e:
            progress("! joint read failed: %s" % e)
            return None
        ret, frame = cap.read()
        det = detector.detect(frame) if ret else None

        info = ["captures accepted: %d" % len(caps)]
        if len(caps) >= 2:
            cl = np.array([c['p_claim'] for c in caps]) * 1000.0
            info.append("spread so far: %.1f mm"
                        % float(np.linalg.norm(cl - cl.mean(axis=0), axis=1).max()))
        info.append("artifact pose: %s"
                    % ("captured - confirm it" if T_0_W is not None
                       else "not captured"))
        if det is None:
            info.append("artifact NOT in view")
        else:
            info.append("reproj: %.1f px   markers: %s" % (det['reproj_px'], det['ids']))
        if T_0_W is not None:
            info.append("T_0_W position [mm]: %s"
                        % np.array2string(T_0_W[:3, 3] * 1000.0, precision=1))

        axes = None
        if det is not None:
            axes = (det['rvec'], det['tvec'], detector.K, detector.dist)
        key = show_frame(
            cap, "CAPTURE 1 - artifact pose in the base frame", info_lines=info,
            axes=axes,
            hint="[SPACE]=capture   [ESC]=finish (>=1 capture)   [r]=clear   [q]=abort")

        if key == KEY_CAPTURE:
            if T_0_W is not None:
                continue           # a capture is pending: confirm it first
            if det is None:
                progress("! nothing to capture: artifact not detected")
                continue
            if len(det['ids']) < MIN_CAPTURE_MARKERS:
                progress("! only %d marker(s) in view - PnP with so few points"
                         % len(det['ids']))
                progress("  is ill-conditioned: move the wrist until %d or more"
                         % MIN_CAPTURE_MARKERS)
                progress("  markers are detected, then capture.")
                continue
            capture = (q_rad, det['T_C_W'])
            frame_cap = frame.copy()
            T_0_W = artifact_pose_in_base(q_rad, zeta, T_6_C, det['T_C_W'])
            _log_capture({'q_rad': np.asarray(q_rad).tolist(),
                          'T_C_W': det['T_C_W'].tolist(),
                          'T_0_W': T_0_W.tolist(),
                          'marker_ids': det['ids'],
                          'corners_px': det['image_points'].tolist(),
                          'reproj_px': float(det['reproj_px'])})
            if os.environ.get('PNP_PROBE') == '1':
                pnp_probe.run_probe(det, detector.K, detector.dist)
            field("captured", "T_0_W position [mm] = %s"
                  % np.array2string(T_0_W[:3, 3] * 1000.0, precision=1))
        elif key == ord('r'):
            if T_0_W is not None:
                T_0_W = capture = frame_cap = None
                progress("capture cleared - press [SPACE] to retake.")
            else:
                progress("nothing to clear.")
            continue
        elif key == KEY_SAVE:
            if T_0_W is not None:
                continue           # confirm or clear the pending capture first
            if not caps:
                progress("! nothing captured yet - press [SPACE] first.")
                continue
            claims = np.array([c['p_claim'] for c in caps])
            D = np.linalg.norm(claims[:, None] - claims[None, :], axis=2)
            # Medoid of the face-centre claims; among captures within
            # MEDOID_TIE_MM of the best, keep the most markers seen.
            Dsum = D.sum(axis=1)
            near = np.where(Dsum <= Dsum.min() + MEDOID_TIE_MM)[0]
            k = int(near[int(np.argmax([caps[i]['n_markers'] for i in near]))])
            spread_mm = float(D.max()) * 1000.0
            field("kept capture", "%d of %d (%d markers); face-centre spread %.1f mm"
                  % (k + 1, len(caps), caps[k]['n_markers'], spread_mm))
            if len(caps) == 1:
                progress("only one capture - no cross-check was possible.")
            elif spread_mm > CAPTURE_AGREE_WARN_MM:
                progress("WARNING: captures disagree by %.1f mm > %.1f mm -"
                         % (spread_mm, CAPTURE_AGREE_WARN_MM))
                progress("         a bad PnP solution is likely among them;")
                progress("         [q] aborts so nothing bad is saved.")
            return caps[k]['T_0_W'], caps[k]['capture']
        elif key == ord('q'):
            return None
        else:
            continue

        # Frozen confirmation: the captured view, the pose printed, the
        # artifact's axes, and the touch point (top-face centre) marked
        # where it sat in that image.
        T_0_6 = flange_pose_base(capture[0], zeta)
        rv_cap, _ = cv2.Rodrigues(capture[1][:3, :3])
        axes_cap = (rv_cap, capture[1][:3, 3].reshape(3, 1),
                    detector.K, detector.dist)
        uv = project_base_to_uv((T_0_W @ np.hstack([p_top_W, 1.0]))[:3],
                                T_0_6 @ T_6_C, detector.K, detector.dist)
        marks = []
        if uv is not None:
            marks.append((uv[0], uv[1], "touch here", (255, 0, 255)))
        frozen_info = ["T_0_W position [mm]: %s"
                       % np.array2string(T_0_W[:3, 3] * 1000.0, precision=1),
                       "cross = the point the cup tip must touch"]
        # Plausibility guard: a bad PnP depth (wrong resolution, oblique
        # view) pushes the face along the camera ray. Warn before accept
        # so a bad capture is retaken, never saved.
        p_W = T_0_W[:3, 3]
        d_flange_mm = np.linalg.norm(p_W - T_0_6[:3, 3]) * 1000.0
        if p_W[2] * 1000.0 < TABLE_Z_MM:
            frozen_info.insert(1, "WARNING: face BELOW the table (z %.1f mm) -"
                                  % (p_W[2] * 1000.0))
            frozen_info.insert(2, "capture is bad: [r] retake, camera closer/frontal")
        elif d_flange_mm > 1500.0:
            frozen_info.insert(1, "WARNING: face %.0f mm from the flange -"
                                  % d_flange_mm)
            frozen_info.insert(2, "implausible: [r] retake, camera closer/frontal")
        while True:
            k = _show_frozen(
                frame_cap, "CAPTURE 1 captured - check the pose, then accept",
                frozen_info, "[SPACE]=accept   [r]=retake   [q]=abort", marks,
                axes=axes_cap)
            if k in (KEY_CAPTURE, KEY_SAVE):
                p_claim = (T_0_W @ np.hstack([p_top_W, 1.0]))[:3]
                caps.append({'T_0_W': T_0_W, 'capture': capture,
                             'p_claim': p_claim, 'n_markers': len(det['ids'])})
                if len(caps) == 1:
                    progress("capture 1 accepted - [SPACE] for another (move"
                             " the wrist between captures), [ESC] to finish.")
                else:
                    d_mm = float(np.linalg.norm(p_claim - caps[-2]['p_claim'])
                                 * 1000.0)
                    field("capture %d accepted" % len(caps),
                          "%.1f mm from capture %d's face centre"
                          % (d_mm, len(caps) - 1))
                    if d_mm > CAPTURE_AGREE_WARN_MM:
                        progress("  WARNING: above %.1f mm - at least one of"
                                 " these two captures is a bad"
                                 % CAPTURE_AGREE_WARN_MM)
                        progress("  PnP solution; retake them ([q] aborts,"
                                 " the log keeps everything).")
                T_0_W = capture = frame_cap = None
                break
            if k == ord('r'):
                progress("capture cleared - press [SPACE] to retake.")
                T_0_W = capture = frame_cap = None
                break
            if k == ord('q'):
                return None


def _touch_panel(info_lines, hint):
    """Status panel for CAPTURE 2: no camera feed, nothing drawn from it."""

    img = np.zeros((120 + max(len(info_lines), 1) * 28, 640, 3), dtype=np.uint8)
    img[:] = (40, 40, 40)
    cv2.putText(img, "CAPTURE 2 - touches on the top face (any tilt is fine)",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(img, hint, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 200, 200), 2)
    for j, ln in enumerate(info_lines):
        cv2.putText(img, ln, (10, 84 + j * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(30) & 0xFF


def capture_touch(arm, zeta, T_0_W, p_top_W, n, p_face):
    """CAPTURE 2: several touches on the top face -> list of touch records or None."""

    touches = []
    while True:
        try:
            q_rad = robot.read_joints_rad(arm)
        except Exception as e:
            progress("! joint read failed: %s" % e)
            return None

        T_0_6 = flange_pose_base(q_rad, zeta)
        tilt = wrist_tilt_deg(T_0_6)

        info = ["touches recorded: %d%s" % (len(touches),
                 "  (need at least %d)" % MIN_TOUCHES if len(touches) < MIN_TOUCHES else "")]
        if touches:
            d_all = np.array([t['d_mm'] for t in touches])
            info.append("d: mean %.2f mm   std %.2f mm   spread %.2f mm"
                        % (d_all.mean(), d_all.std(ddof=1), d_all.max() - d_all.min()))
        info.append("wrist tilt now: %.1f deg - any tilt is fine, avoid grazing" % tilt)
        info.append("flange-to-face-centre distance [mm]: %.0f"
                    % (np.linalg.norm(p_face - T_0_6[:3, 3]) * 1000.0))

        key = _touch_panel(
            info,
            "[SPACE]=record touch   [r]=remove last   [c]=clear all   "
            "[ESC]=save   [q]=abort")

        if key == KEY_CAPTURE:
            d_i, n_z = touch_d_estimate(T_0_6, n, p_face)
            z = T_0_6[:3, :3] @ np.array([0.0, 0.0, 1.0])
            p_contact_W = (np.linalg.inv(T_0_W) @
                           np.hstack([T_0_6[:3, 3] + d_i * z, 1.0]))[:3]
            touch = {
                'q_rad': q_rad.copy(), 'T_0_6': T_0_6,
                'd_mm': d_i * 1000.0, 'tilt_deg': tilt,
                'inplane_mm': float(np.linalg.norm(p_contact_W - p_top_W) * 1000.0),
                'graze': abs(n_z) < GRAZE_COS,
            }
            touches.append(touch)
            field("touch %d" % len(touches),
                  "d = %+.2f mm   tilt = %.1f deg   contact %.1f mm from the face centre"
                  % (touch['d_mm'], tilt, touch['inplane_mm']))
            if touch['graze']:
                progress("WARNING: nearly parallel to the face - this touch's d is"
                         " unreliable, consider [r]")
        elif key == ord('r'):
            if touches:
                touches.pop()
                progress("last touch removed (%d left)." % len(touches))
            else:
                progress("nothing to remove.")
        elif key == ord('c'):
            touches = []
            progress("all touches cleared.")
        elif key == KEY_SAVE:
            if len(touches) < MIN_TOUCHES:
                progress("! %d touches recorded, but at least %d are needed for "
                         "the consistency check." % (len(touches), MIN_TOUCHES))
                continue
            progress("touches accepted.")
            return touches
        elif key == ord('q'):
            return None


def report_and_save(T_0_W, touches, p_top_W, T_6_C, capture):
    """Solve d from the touches, build T_6_G and T_G_C, print the student-record."""

    d_mm = np.array([t['d_mm'] for t in touches])
    d = float(d_mm.mean()) / 1000.0
    d_std_mm = float(d_mm.std(ddof=1))
    d_spread_mm = float(d_mm.max() - d_mm.min())

    T_6_G = np.eye(4)
    T_6_G[2, 3] = d                      # cup tip lies d along the flange +z axis
    T_G_C = np.linalg.inv(T_6_G) @ T_6_C

    # T_G_W is pose-dependent (each touch lands at its own in-plane point), so
    # the touch that landed closest to the face centre is kept.
    best = min(touches, key=lambda t: t['inplane_mm'])
    T_G_W = np.linalg.inv(best['T_0_6'] @ T_6_G) @ T_0_W

    print()
    banner("GRIPPER CALIBRATION RESULT (multi-touch)")
    field("touches used", "%d" % len(touches))
    heading("per-touch touches")
    for k, t in enumerate(touches, 1):
        flags = "GRAZE (ill-conditioned)" if t['graze'] else ""
        field("touch %d" % k,
              "d %10.2f mm   tilt %6.1f deg   contact %8.1f mm   %s"
              % (t['d_mm'], t['tilt_deg'], t['inplane_mm'], flags))
    field("d stats", "mean %.2f / std %.2f / spread %.2f mm"
          % (d * 1000.0, d_std_mm, d_spread_mm))
    field("nominal", "TOOL_OFFSET_MM %.2f mm for reference" % TOOL_OFFSET_MM)
    if abs(d * 1000.0 - TOOL_OFFSET_MM) > 20.0:
        progress("WARNING: fitted d differs from the nominal %.1f mm by %.1f mm"
                 % (TOOL_OFFSET_MM, abs(d * 1000.0 - TOOL_OFFSET_MM)))
        progress("         the nominal is a rough tape measure, but a gap this")
        progress("         large usually means a bad CAPTURE 1 - retake it.")
    if d <= 0:
        progress("WARNING: d is not positive - the tip should sit in FRONT of")
        progress("         the flange along +z. Check the touches and retake.")
    if d_spread_mm > CONSISTENCY_WARN_MM:
        progress("WARNING: per-touch d spread %.2f mm > %.2f mm - the touches"
                 % (d_spread_mm, CONSISTENCY_WARN_MM))
        progress("         disagree. Check the GRAZE flags and retake outliers.")
    inplane_mm = np.array([t['inplane_mm'] for t in touches])
    if inplane_mm.max() > INPLANE_WARN_MM:
        progress("WARNING: contacts up to %.1f mm from the face centre"
                 % inplane_mm.max())
        progress("         (> %.1f mm): the touches are landing away from where"
                 % INPLANE_WARN_MM)
        progress("         CAPTURE 1 puts the face centre - CAPTURE 1 is suspect.")
    field("T_G_C", "translation [mm] %s"
          % np.array2string(T_G_C[:3, 3] * 1000.0, precision=1))
    field("T_G_W", "translation [mm] %s   (artifact relative to the tool at the"
          % np.array2string(T_G_W[:3, 3] * 1000.0, precision=1))
    progress("           touch closest to the face centre)")

    data = {
        'T_6_G': T_6_G,
        'T_G_C': T_G_C,
        'T_G_W': T_G_W,
        'tool_offset_mm': d * 1000.0,
        'T_0_W': T_0_W,
        'top_point_artifact_mm': p_top_W * 1000.0,
        'touch_q_rad': np.array([t['q_rad'] for t in touches]),
        'touch_d_mm': d_mm,
        'touch_tilt_deg': np.array([t['tilt_deg'] for t in touches]),
        'touch_inplane_mm': np.array([t['inplane_mm'] for t in touches]),
        'd_std_mm': d_std_mm,
        'd_spread_mm': d_spread_mm,
        'capture_q_rad': capture[0],
        'T_C_W_capture': capture[1],
        'top_marker_id': TOP_MARKER_ID,
    }
    np.save(OUT_FILE, data, allow_pickle=True)
    field("saved", OUT_FILE)
    progress("Record the per-touch d values, their spread, and T_G_W in your lab book.")


def main():
    banner("STAGE 1 - GRIPPER CALIBRATION (several camera captures + several touches)")
    progress("CAPTURE 1: [SPACE] captures the artifact's pose and freezes the frame")
    progress("           so you can check it before accepting; take several captures,")
    progress("           moving the wrist between them - the best-agreeing one is kept.")
    progress("CAPTURE 2: move the arm BY HAND and touch the artifact's TOP face (the")
    progress("           flat face carrying marker %d) with the cup tip several times:"
             % TOP_MARKER_ID)
    progress("           any point and any tilt are fine, at least %d touches. [SPACE]"
             % MIN_TOUCHES)
    progress("           records, [r] removes the last, [c] clears all, [ESC] saves.")
    print()

    arm = robot.connect_arm()
    cap = open_camera()
    try:
        K, dist_coeffs = load_camera_intrinsics()
        zeta, T_6_C = load_calibration_results()
        detector = aruco_artifact_detector.ArucoArtifactDetector(K, dist_coeffs)
        p_top_W = top_face_centre(detector.marker_world)

        capture = capture_artifact_pose(arm, cap, detector, zeta, T_6_C, p_top_W)
        if capture is None:
            progress("Aborted - nothing saved.")
            return
        T_0_W, capture = capture

        n, p_face = top_face_plane(T_0_W, detector.marker_world)
        print()
        progress("Now move the arm manually and touch the artifact's TOP face")
        progress("several times - any point on the face, any wrist tilt.")
        print()
        touches = capture_touch(arm, zeta, T_0_W, p_top_W, n, p_face)
        if touches is None:
            progress("Aborted - nothing saved.")
            return

        report_and_save(T_0_W, touches, p_top_W, T_6_C, capture)
    finally:
        cap.release()
        arm.disconnect()


def self_check():
    """Check artifact_pose_in_base with no robot, camera or data files."""
    from ik_lite6 import get_nominal_zeta
    from scipy.spatial.transform import Rotation

    def rigid(T):
        return (T.shape == (4, 4)
                and np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9)
                and np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
                and np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=1e-9))

    banner('ARTIFACT POSE SELF-CHECK (Task 1: artifact_pose_in_base)')
    try:
        zeta = get_nominal_zeta()
        q_rad = np.zeros(6)
        T_0_6 = flange_pose_base(q_rad, zeta)

        # Case 1: identity T_6_C and T_C_W -> the FK pose itself.
        T = artifact_pose_in_base(q_rad, zeta, np.eye(4), np.eye(4))
        ok1 = rigid(T) and np.allclose(T, T_0_6, atol=1e-9)
        field('identity chain', 'OK' if ok1 else
              'FAIL: with both transforms identity the answer must be the FK pose')

        # Case 2: round trip. T_0_W is built by hand and T_C_W is whatever
        # camera pose would produce it through the given T_6_C; the answer
        # must be T_0_W again. A real rotation in T_6_C means a wrong chain
        # order cannot pass.
        T_0_W = np.eye(4)
        T_0_W[:3, :3] = Rotation.from_euler('xyz', [0.0, np.pi, np.pi / 4]).as_matrix()
        T_0_W[:3, 3] = [0.35, -0.12, 0.08]
        T_6_C = np.eye(4)
        T_6_C[:3, :3] = Rotation.from_euler('x', np.pi / 2).as_matrix()
        T_6_C[:3, 3] = [0.02, -0.03, 0.075]
        T_C_W = np.linalg.inv(T_0_6 @ T_6_C) @ T_0_W
        T = artifact_pose_in_base(q_rad, zeta, T_6_C, T_C_W)
        ok2 = rigid(T) and np.allclose(T, T_0_W, atol=1e-8)
        field('round trip', 'OK' if ok2 else
              'FAIL: chain order is wrong (want T_0_6 @ T_6_C @ T_C_W)')

        # Case 3: pure translations, expected pose written out as numbers
        # (FK at q = 0 with the nominal zeta; t_6_C = [0.10, 0, 0],
        # t_C_W = [0, 0.05, 0]).
        T_6_C = np.eye(4)
        T_6_C[:3, 3] = [0.10, 0.0, 0.0]
        T_C_W = np.eye(4)
        T_C_W[:3, 3] = [0.0, 0.05, 0.0]
        T = artifact_pose_in_base(q_rad, zeta, T_6_C, T_C_W)
        T_want = np.array([[1.0, 0.0, 0.0, 0.187],
                           [0.0, -1.0, 0.0, -0.05],
                           [0.0, 0.0, -1.0, 0.1542],
                           [0.0, 0.0, 0.0, 1.0]])
        ok3 = rigid(T) and np.allclose(T, T_want, atol=1e-9)
        field('translation case', 'OK' if ok3 else
              'FAIL: the offsets must rotate with the flange, not sit on top of p_fk')
    except NotImplementedError:
        progress('! artifact_pose_in_base is not filled in yet - nothing to check.')
        return False
    print()
    ok = ok1 and ok2 and ok3
    progress('All checks OK' if ok else
             'CHECK FAILED: fix artifact_pose_in_base, then run this check again.')
    return ok


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        sys.exit(0 if self_check() else 1)
    main()
