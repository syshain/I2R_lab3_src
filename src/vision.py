"""Colour-block detection + one-shot pose estimation."""

import cv2
import numpy as np
from scipy.optimize import minimize

from lab_config import (BLOCK_SIDE_MM, COLOR_THRESHOLDS, MAX_AREA_FRAC,
                        MIN_AREA_PX, MIN_CONFIDENCE)

_FIT_LOSS_MAX = 0.05           # above this the silhouette fit is rejected
_YAW_SCAN_DEG = np.arange(0.0, 90.0, 15.0)   # coarse seeds; square face -> yaw mod 90


def rgb_color_mask(frame_bgr, color):
    """RGB mask for one colour, OR-ing the bands in COLOR_THRESHOLDS[color]."""
    mask = None
    for band in COLOR_THRESHOLDS[color]:
        lo = np.array([band['b_lo'], band['g_lo'], band['r_lo']], np.uint8)
        hi = np.array([band['b_hi'], band['g_hi'], band['r_hi']], np.uint8)
        m = cv2.inRange(frame_bgr, lo, hi)
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    return mask


def _best_blob(mask):
    """The best square-ish blob in a mask -> tuple or None."""

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(mask.shape[0] * mask.shape[1]) 
    best = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA_PX or area > MAX_AREA_FRAC * img_area:
            continue
        rect = cv2.minAreaRect(cnt)
        rect_area = max(rect[1][0] * rect[1][1], 1e-9)
        fill = area / rect_area
        per = max(cv2.arcLength(cnt, True), 1e-9)
        circ = min(4.0 * np.pi * area / (per * per), 1.0)
        conf = 0.6 * fill + 0.4 * circ
        if conf < MIN_CONFIDENCE:
            continue
        if best is None or conf > best[3]:
            M = cv2.moments(cnt)
            centroid = (M['m10'] / M['m00'], M['m01'] / M['m00'])
            best = (centroid, cv2.boundingRect(cnt), area, conf, rect, cnt)
    return best


def detect_color_block(frame, color, K, dist_coeffs):
    """
    One frame -> detection dict for one colour, or {'mask': ...}
    Function arguments are:
    frame       : from the camera's live feed
    color       : one of the two color bands tuned with the sliders
    K           : Camera matrix obtained from Lab 1's calibration. (Where does the focal length live? and which of the two nominal focal lengths should you consider?)
    dist_coeffs : Distortion coefficients obtained from Lab 1's calibration.

    The silhouette in pixels (w) is defined below. Where might you get S from?
    Implement Z as depth_m from Sec. 6.4 in the handout (ensure it is defined in metres) then comment out / delete the raise statement below
    """

    frame_u = cv2.undistort(frame, K, dist_coeffs)
    mask = rgb_color_mask(frame_u, color)
    blob = _best_blob(mask)
    if blob is None:
        return {'mask': mask}
    centroid, bbox, area, conf, rect, cnt = blob
    s_px = 0.5 * (rect[1][0] + rect[1][1]) # silhouette in px. (w)
    raise NotImplementedError(
        "Task 3, step 6.5(b): set depth_m from Section 6.4's formula. The "
        "focal length, the block's measured side in metres, and the mean of "
        "the two sides of the minimum-area rectangle (s_px above).")
    return {'center_px': np.asarray(centroid, dtype=float),
            'bbox_px': bbox, 'rect': rect, 'contour': cnt,
            'depth_m': depth_m, 'confidence': float(conf), 'mask': mask}


def unproject_to_base(u, v, depth_m, K, T_cam):
    """Pixel (u, v) at depth_m along its ray -> point in the BASE frame (m)."""

    d_cam = depth_m * np.array([(u - K[0, 2]) / K[0, 0],
                                (v - K[1, 2]) / K[1, 1], 1.0])
    return T_cam[:3, :3] @ d_cam + T_cam[:3, 3]


def project_base_to_uv(p_base, T_cam, K, dist_coeffs):
    """Base-frame point -> (u, v) pixels on the RAW feed, or None if behind."""

    p_cam = T_cam[:3, :3].T @ (np.asarray(p_base, dtype=float) - T_cam[:3, 3])
    if p_cam[2] <= 0:
        return None
    uv, _ = cv2.projectPoints(p_cam.reshape(1, 1, 3).astype(np.float64),
                              np.zeros(3), np.zeros(3), K, dist_coeffs)
    return float(uv[0, 0, 0]), float(uv[0, 0, 1])


def compute_detection(frame, color, K, dist_coeffs, T_flange, T_ee_cam):
    """detect_color_block + chain into the base frame. None if not seen."""

    det = detect_color_block(frame, color, K, dist_coeffs)
    if 'center_px' not in det:
        return None
    T_cam = T_flange @ T_ee_cam
    p_block = unproject_to_base(det['center_px'][0], det['center_px'][1],
                                det['depth_m'], K, T_cam)
    p_flange = T_flange[:3, 3].copy()
    out = dict(det)
    out.update({'p_block_base': p_block, 'p_flange_base': p_flange,
                'dist_flange_mm': float(np.linalg.norm(p_block - p_flange) * 1000.0),
                'xy_gap_mm': float(np.linalg.norm(p_block[:2] - p_flange[:2]) * 1000.0),
                'depth_mm': float(det['depth_m'] * 1000.0)})
    return out


def estimate_block_yaw(det, T_cam_base):
    """Block yaw from the blob's edge angle + the camera's own yaw. Naive."""

    rect = det['rect']
    box = cv2.boxPoints(rect)
    theta = np.arctan2(box[1][1] - box[0][1], box[1][0] - box[0][0])
    R = T_cam_base[:3, :3]
    alpha = np.arctan2(R[1, 0], R[0, 0])
    psi = alpha - theta
    return float((psi + np.pi) % (2.0 * np.pi) - np.pi)


def _block_corners(p_top_m, yaw):
    """The 8 corners of the hypothesised block, BASE frame (m). Top face."""

    S = BLOCK_SIDE_MM / 1000.0
    half = S / 2.0
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    local = np.array([[-half, -half, 0.0], [half, -half, 0.0],
                      [half, half, 0.0], [-half, half, 0.0],
                      [-half, -half, -S], [half, -half, -S],
                      [half, half, -S], [-half, half, -S]])
    return (Rz @ local.T).T + np.asarray(p_top_m, dtype=float)


def _rect_measures(rect):
    """(centre, sorted extents, in-image edge angle folded to [0, pi/2))."""

    box = cv2.boxPoints(rect)
    theta = np.mod(np.arctan2(box[1][1] - box[0][1],
                              box[1][0] - box[0][0]), np.pi / 2)
    return (np.asarray(rect[0], dtype=float),
            np.sort(np.asarray(rect[1], dtype=float)), theta)


def _project_base(pts_base, T_cam, K):
    """Base-frame points (N, 3) -> (N, 2) pixels through K, NO distortion."""

    R, t = T_cam[:3, :3], T_cam[:3, 3]
    p_cam = (np.asarray(pts_base, dtype=float) - t) @ R   # rows of R^T p_cam
    uv, _ = cv2.projectPoints(p_cam.reshape(-1, 1, 3).astype(np.float64),
                              np.zeros(3), np.zeros(3), K, np.zeros(5))
    return uv.reshape(-1, 2)


def _fit_loss(params, rect_real, K, T_cam):
    """Silhouette mismatch of a hypothesised (x, y, z, yaw) against the measured."""

    x, y, z, yaw = params
    uv = _project_base(_block_corners(np.array([x, y, z]), yaw),
                       T_cam, K)
    c_f, e_f, th_f = _rect_measures(cv2.minAreaRect(uv.astype(np.float32)))
    c_r, e_r, th_r = rect_real
    dth = np.mod(th_f - th_r + np.pi / 4, np.pi / 2) - np.pi / 4
    return float((((e_f - e_r) / e_r) ** 2).sum()
                 + (np.linalg.norm(c_f - c_r) / e_r.mean()) ** 2
                 + (dth / (np.pi / 4)) ** 2)


def fit_block_pose(det, K, T_cam):
    """One detection -> (p_top_base (m, 3), yaw_rad, info dict)."""

    u, v = det['center_px']
    d_cam = det['depth_m'] * np.array([(u - K[0, 2]) / K[0, 0],
                                       (v - K[1, 2]) / K[1, 1], 1.0])
    ray_base = T_cam[:3, :3] @ (d_cam / np.linalg.norm(d_cam))
    tilt_deg = float(np.degrees(np.arccos(np.clip(-ray_base[2], -1.0, 1.0))))
    p_naive = T_cam[:3, :3] @ d_cam + T_cam[:3, 3]

    rect_real = _rect_measures(det['rect'])
    seeds = [(p_naive[0], p_naive[1], p_naive[2], np.deg2rad(a))
             for a in _YAW_SCAN_DEG]
    x0 = min(seeds, key=lambda s: _fit_loss(s, rect_real, K, T_cam))
    res = minimize(_fit_loss, x0, args=(rect_real, K, T_cam),
                   method='Nelder-Mead',
                   options={'xatol': 1e-5, 'fatol': 1e-7, 'maxiter': 600})
    info = {'tilt_deg': tilt_deg, 'fit_loss': float(res.fun),
            'naive_used': False,
            'z_naive_mm': float(p_naive[2] * 1000.0)}
    if res.fun > _FIT_LOSS_MAX:
        yaw = estimate_block_yaw(det, T_cam)
        info['naive_used'] = True
        return p_naive, yaw, info
    x, y, z, yaw = res.x
    yaw = float((yaw + np.pi) % (2.0 * np.pi) - np.pi)
    return np.array([x, y, z]), yaw, info


def one_shot_estimate(frame, color, K, dist_coeffs, T_flange, T_ee_cam):
    """One frame -> the block's top-face pose in the BASE frame, or None."""

    det = detect_color_block(frame, color, K, dist_coeffs)
    if 'center_px' not in det:
        return None
    T_cam = T_flange @ T_ee_cam
    p_top, yaw, info = fit_block_pose(det, K, T_cam)
    return {'p_block_base': p_top, 'yaw_rad': yaw,
            'depth_mm': float(np.linalg.norm(p_top - T_cam[:3, 3]) * 1000.0),
            'tilt_deg': info['tilt_deg'], 'fit_loss': info['fit_loss'],
            'naive_used': info['naive_used'],
            'z_naive_mm': info['z_naive_mm'],
            'confidence': det['confidence'], 'center_px': det['center_px'],
            'bbox_px': det['bbox_px'], 'rect': det['rect'],
            'mask': det['mask']}


def self_check():
    """Check the depth line in detect_color_block with no camera."""
    from reporting import banner, field, progress

    banner('DEPTH SELF-CHECK (Task 3: detect_color_block)')
    # The test colour is the middle of the shipped red band, so pairs who
    # edited COLOR_THRESHOLDS for their own cubes still pass.
    band = COLOR_THRESHOLDS['2'][0]
    colour = np.array([(band['b_lo'] + band['b_hi']) // 2,
                       (band['g_lo'] + band['g_hi']) // 2,
                       (band['r_lo'] + band['r_hi']) // 2], np.uint8)
    K = np.array([[1000.0, 0.0, 960.0],
                  [0.0, 1000.0, 540.0],
                  [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    try:
        dets = []
        # 100 px and 50 px squares, then a 100 x 60 px rectangle: a block seen
        # at an angle is not square, and the formula takes the MEAN of the
        # two sides of the minimum-area rectangle.
        for w_px, h_px in ((100, 100), (50, 50), (100, 60)):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            cv2.rectangle(frame, (460, 490), (460 + w_px, 490 + h_px),
                          tuple(int(c) for c in colour), -1)
            dets.append(detect_color_block(frame, '2', K, dist))
        d_far, d_near, d_oblong = dets
        s_far = 0.5 * (d_far['rect'][1][0] + d_far['rect'][1][1])
        s_near = 0.5 * (d_near['rect'][1][0] + d_near['rect'][1][1])
        depth_want = K[0, 0] * (BLOCK_SIDE_MM / 1000.0) / s_far
        ok_abs = (np.isfinite(d_far['depth_m']) and d_far['depth_m'] > 0.0
                  and np.isclose(d_far['depth_m'], depth_want, rtol=1e-6))
        field('depth, 100 px block',
              '%.4f m (want %.4f m from BLOCK_SIDE_MM = %.1f)'
              % (d_far['depth_m'], depth_want, BLOCK_SIDE_MM))
        prod_far = d_far['depth_m'] * s_far
        prod_near = d_near['depth_m'] * s_near
        ok_inv = np.isclose(prod_far, prod_near, rtol=1e-6)
        field('depth x s_px, 100 px vs 50 px',
              'equal (%.3f, %.3f)' % (prod_far, prod_near) if ok_inv else
              'FAIL: %.3f vs %.3f - the formula is inverted or misuses s_px'
              % (prod_far, prod_near))
        s_obl = 0.5 * (d_oblong['rect'][1][0] + d_oblong['rect'][1][1])
        depth_obl = K[0, 0] * (BLOCK_SIDE_MM / 1000.0) / s_obl
        ok_mean = np.isclose(d_oblong['depth_m'], depth_obl, rtol=1e-6)
        field('100 x 60 px blob', 'OK' if ok_mean else
              'FAIL: %.4f m, want %.4f m - use the mean of the two sides (s_px)'
              % (d_oblong['depth_m'], depth_obl))
        ok_centre = np.allclose(d_far['center_px'], [510.0, 540.0], atol=3.0)
        field('block centre', 'OK' if ok_centre else
              'FAIL: want [510, 540] px')
    except NotImplementedError:
        progress('! detect_color_block is not filled in yet - nothing to check.')
        return False
    print()
    ok = ok_abs and ok_inv and ok_mean and ok_centre
    progress('All checks OK' if ok else
             'CHECK FAILED: fix the depth line in detect_color_block, '
             'then run this check again.')
    return ok


if __name__ == '__main__':
    import sys
    sys.exit(0 if self_check() else 1)
