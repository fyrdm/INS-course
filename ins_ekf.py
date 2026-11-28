"""
Strapdown INS + 15-state error-state Kalman filter with zero-velocity updates.

This is the standard approach for IMU-only navigation with stops (ZUPT-aided INS,
as used in e.g. foot-mounted pedestrian navigation):

  * The IMU is integrated with full strapdown mechanisation:
      attitude  <- gyroscope
      velocity  <- rotated specific force + gravity
      position  <- velocity
  * A Kalman filter estimates the ERRORS of that integration:
      dx = [dp(3), dv(3), phi(3) attitude error, dba(3) accel bias, dbg(3) gyro bias]
  * When the IMU is still, two pseudo-measurements are applied:
      ZUPT: velocity = 0          (observes velocity, and through it tilt and accel bias)
      ZARU: angular rate = 0      (observes gyro bias)

Compared with the Kalman filter in state.py (which only smooths an already rotated
acceleration), the key difference is that attitude is part of the state. A 1 deg tilt
error leaks 0.17 m/s^2 of gravity into horizontal acceleration, and the ZUPT can see
and correct this.

Conventions: navigation frame is z-up, C maps body -> nav, C_true = Exp(phi) C_est.
"""
import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def so3_exp(phi):
    """Rotation matrix for rotation vector phi (Rodrigues formula)."""
    angle = np.linalg.norm(phi)
    if angle < 1e-12:
        return np.eye(3) + skew(phi)
    k = skew(phi / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def initial_alignment(f_static, yaw=0.0):
    """Roll and pitch from the mean specific force at rest (gravity direction).
    Yaw cannot be observed with an IMU alone, so it is set to `yaw`."""
    fx, fy, fz = f_static.mean(axis=0)
    roll = np.arctan2(fy, fz)
    pitch = np.arctan2(-fx, np.hypot(fy, fz))
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def detect_static(f, w, g, dt, win_sec=0.5, gyro_thresh=0.05, acc_thresh=0.15):
    """Still-period detector that does not depend on attitude or bias estimates:
    moving-window mean of |w| and of | |f| - g |."""
    from scipy.ndimage import uniform_filter1d
    n = max(1, int(round(win_sec / dt)))
    gyro = uniform_filter1d(np.linalg.norm(w, axis=1), n)
    acc = uniform_filter1d(np.abs(np.linalg.norm(f, axis=1) - g), n)
    return (gyro < gyro_thresh) & (acc < acc_thresh), gyro, acc


def run_ins(f, w, dt, is_static, n_init,
            sigma_acc=0.02, sigma_gyro=0.003,
            sigma_ba_rw=1e-4, sigma_bg_rw=1e-5,
            sigma_zupt=0.01, sigma_zaru=0.003,
            use_zaru=True, stop_height=None, sigma_height=0.01):
    """Run the ZUPT-aided strapdown INS.

    f, w : (N,3) specific force [m/s^2] and angular rate [rad/s], body frame
    dt   : sample period [s] (scalar or (N,) array)
    is_static : (N,) bool, from detect_static
    n_init : number of initial samples known to be still (alignment, initial biases)
    stop_height : if not None, every stop is assumed to be on the same flat surface
                  (e.g. a table), so z = stop_height is applied as an extra measurement
                  during still periods. This uses prior knowledge of the experiment.
    Returns dict with p, v, C (N,3,3), ba, bg, P_diag.
    """
    N = len(f)
    dt = np.broadcast_to(np.asarray(dt, float), (N,))

    # --- initialisation -----------------------------------------------------------
    g = np.linalg.norm(f[:n_init].mean(axis=0))       # local gravity magnitude seen by this IMU
    g_n = np.array([0.0, 0.0, -g])
    C = initial_alignment(f[:n_init])
    bg = w[:n_init].mean(axis=0)
    ba = np.zeros(3)
    p = np.zeros(3)
    v = np.zeros(3)

    P = np.diag(np.r_[np.full(3, 1e-6), np.full(3, 1e-6),
                      np.full(3, np.radians(1.0) ** 2),
                      np.full(3, 0.05 ** 2), np.full(3, np.radians(0.1) ** 2)])

    H_zupt = np.zeros((3, 15)); H_zupt[:, 3:6] = np.eye(3)
    H_zaru = np.zeros((3, 15)); H_zaru[:, 12:15] = np.eye(3)
    R_zupt = np.eye(3) * sigma_zupt ** 2
    R_zaru = np.eye(3) * sigma_zaru ** 2
    I15 = np.eye(15)

    out_p = np.zeros((N, 3)); out_v = np.zeros((N, 3)); out_C = np.zeros((N, 3, 3))
    out_ba = np.zeros((N, 3)); out_bg = np.zeros((N, 3)); out_P = np.zeros((N, 15))
    out_p[0], out_v[0], out_C[0], out_bg[0], out_P[0] = p, v, C, bg, np.diag(P)

    for k in range(1, N):
        h = dt[k]
        fk = f[k] - ba
        wk = w[k] - bg

        # --- strapdown mechanisation --------------------------------------------------
        C = C @ so3_exp(wk * h)
        a_n = C @ fk + g_n
        p = p + v * h + 0.5 * a_n * h ** 2
        v = v + a_n * h

        # --- error-state covariance propagation --------------------------------------
        F = np.zeros((15, 15))
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -skew(C @ fk)
        F[3:6, 9:12] = -C
        F[6:9, 12:15] = -C
        Phi = I15 + F * h

        G = np.zeros((15, 12))
        G[3:6, 0:3] = C
        G[6:9, 3:6] = C
        G[9:12, 6:9] = np.eye(3)
        G[12:15, 9:12] = np.eye(3)
        Qc = np.diag(np.r_[np.full(3, sigma_acc ** 2), np.full(3, sigma_gyro ** 2),
                           np.full(3, sigma_ba_rw ** 2), np.full(3, sigma_bg_rw ** 2)])
        P = Phi @ P @ Phi.T + G @ Qc @ G.T * h

        # --- zero-velocity (+ zero angular rate) update ------------------------------
        if is_static[k]:
            if use_zaru:
                H = np.vstack([H_zupt, H_zaru])
                R = np.block([[R_zupt, np.zeros((3, 3))], [np.zeros((3, 3)), R_zaru]])
                y = np.r_[0.0 - v, w[k] - bg]
            else:
                H, R, y = H_zupt, R_zupt, -v
            if stop_height is not None:
                H_h = np.zeros((1, 15)); H_h[0, 2] = 1.0
                H = np.vstack([H, H_h])
                R = np.block([[R, np.zeros((R.shape[0], 1))],
                              [np.zeros((1, R.shape[0])), np.array([[sigma_height ** 2]])]])
                y = np.r_[y, stop_height - p[2]]
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            dx = K @ y
            I_KH = I15 - K @ H
            P = I_KH @ P @ I_KH.T + K @ R @ K.T          # Joseph form

            # inject the estimated errors into the nominal state, then reset dx = 0
            p = p + dx[0:3]
            v = v + dx[3:6]
            C = so3_exp(dx[6:9]) @ C
            ba = ba + dx[9:12]
            bg = bg + dx[12:15]

        out_p[k], out_v[k], out_C[k] = p, v, C
        out_ba[k], out_bg[k], out_P[k] = ba, bg, np.diag(P)

    return dict(p=out_p, v=out_v, C=out_C, ba=out_ba, bg=out_bg, P_diag=out_P, g=g)


def rpy_from_C(C):
    """Roll, pitch, yaw [rad] from body->nav rotation matrices (N,3,3)."""
    roll = np.arctan2(C[:, 2, 1], C[:, 2, 2])
    pitch = -np.arcsin(np.clip(C[:, 2, 0], -1, 1))
    yaw = np.arctan2(C[:, 1, 0], C[:, 0, 0])
    return np.c_[roll, pitch, yaw]


def dedrift_velocity(v, is_static, dt):
    """Offline post-processing for plotting: inside each motion segment the velocity
    error at the next stop is known (the stop says v = 0), so remove it linearly over
    the segment and re-integrate position. Removes the spikes the forward filter shows
    just before each ZUPT correction."""
    v = v.copy()
    st = is_static.astype(int)
    starts = np.flatnonzero(np.diff(st) == -1) + 1
    stops = np.flatnonzero(np.diff(st) == 1) + 1
    for a in starts:
        b = stops[stops > a]
        if len(b) == 0:
            continue
        b = b[0]
        err = v[b - 1]
        s = (np.arange(a, b) - a + 1) / (b - a)
        v[a:b] -= s[:, None] * err
    v[is_static] = 0
    return np.cumsum(v * dt, axis=0)
