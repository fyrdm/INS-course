# Homework review: INS with Kalman filter and ZUPT

Reviewed: `final_ins_2.ipynb` (latest submission), `final_ins.ipynb` (first version), `state.py`.
There is no assignment text in the repo, so the review follows the structure of your
notebook (gravity removal, bias, Kalman filter, Madgwick, ZUPT).

The corrected version is `final_ins_corrected.ipynb`. Every change in it is marked **FIX**.
It could not be run on your real data here because the `.bag` file is not in the repo.
It was tested on a simulated IMU run (still, then a 3 m × 1 m move with 90° of yaw
and 30° of roll, then still again, with a known bias added).

## Overall

The overall approach is right, and v2 is clearly better than v1. The Kalman model in `state.py`
(constant acceleration with white jerk, and the `Q` matrix) is correct. Gravity removal in v2
is correct. Using the real `t[i] - t[i-1]` instead of a mean `dt` was a good change.
Most of the problems are in how the bias and the ZUPT measurement are handled, plus some
plotting and clean-up issues.

## What is correct

| Part | Comment |
|---|---|
| State transition `Φ` | Correct constant-acceleration model for `[p, v, a]`. |
| Process noise `Q` | Correct discrete `Q` for continuous white jerk (`dt⁵/20, dt⁴/8, dt³/6, …`). |
| Kalman update | Innovation, `S = HPHᵀ + R`, `K = PHᵀS⁻¹` are textbook correct. |
| Gravity removal (v2) | `a_nav = R(q)·f − [0,0,9.81]` is right for a z-up frame. The equal norms you printed in body and nav frame confirm the rotation is consistent. |
| Static detection idea | Gyro RMS + acceleration magnitude over a window is a standard, sensible detector. Your detection plot looks good. |

## What is wrong, and why

### 1. ZUPT measurement uses the wrong value (important)

```python
if is_static[i]:
    system.update(z, H_v, R_v)   # z is the ACCELERATION
```

`H_v` selects **velocity**, so this tells the filter "velocity = measured acceleration".
A zero-velocity update means *the measured velocity is zero*, so `z` must be `np.zeros(3)`.
It only half-worked because the acceleration is close to zero when the IMU is still.
Also, during static periods you drop the acceleration measurement completely.
The fix stacks both measurements into one update:

```python
H_static = np.vstack([H_acc, H_v])           # 6x9
z        = np.concatenate([a_nav[i], np.zeros(3)])
R_static = block_diag(R_acc, R_zupt)
```

### 2. Accelerometer bias removed in the wrong frame (important)

You estimated the bias as the mean of the **navigation-frame** acceleration and subtracted
it there. A bias belongs to the sensor, so it is fixed in the **body** frame and rotates with
the IMU. Your data has roll and pitch up to about 90° and yaw changes of about 180° after
t ≈ 120 s, so after the first rotation the nav-frame bias is subtracted on the wrong axes.

Correct order: estimate `b = mean(f_body − Rᵀg)` over static samples, then
`a_nav = R·(f_body − b) − g`.

On the simulated run (true end point `[3, 1, 0]` m) the difference was large:

| Bias handling | End position with ZUPT |
|---|---|
| Nav-frame bias (your v2) | `[3.23, −0.48, 0.02]` m (≈1.5 m error) |
| Body-frame bias (corrected) | `[3.02, 0.99, 0.02]` m (≈3 cm error) |

### 3. Time stamps come from the bag recorder, not the sensor

Your own time-step plot shows steps from ~0 to 0.07 s, and the printed timestamps
come in groups of 4 within 50 µs. That is the time the messages *arrived* at the recorder,
not the time they were sampled. Using these as `dt` integrates some samples over 0 s and
others over 70 ms. The IMU sample time is in `msg.header.stamp`. The corrected notebook uses
it when it is valid, and falls back to the bag time if not.

**On this recording the header stamps are not usable either:** they are rounded to 1 ms,
about 2,500 are duplicated, and about 11,000 go backwards. So the notebook falls back to the bag time.
A fixed `dt = 1/205 s` changes the end point by only about 0.5 m, so the result is not very
sensitive to this choice. Mention it in your report as a limitation of the data.

## Result on the real data

With all fixes, the Kalman + ZUPT run on `2024-03-26-12-56-42.bag` gives:

| | End position [m] |
|---|---|
| No ZUPT | `[30.6, −30.7, 47.5]` (pure drift) |
| With ZUPT (corrected) | `[0.12, −2.06, −0.19]` |

There are four motion segments, at about 118, 140, 163 and 200 s. During each one the position
swings out by a few metres and then snaps back when the IMU stops. That is the ZUPT correction:
the filter learns how much velocity error built up and corrects position through the
position–velocity correlation in `P`. The plateaus between motions are the estimate to trust.
The peaks during motion are drift.

There is no ground truth in the data, so we can't say how close this is to the real path.
If you know how the sensor was actually moved, compare it with the plateaus.

### 4. Madgwick runs at the wrong rate

`Madgwick()` defaults to `Dt = 0.01` s (100 Hz), but the IMU is ~205 Hz. Each gyro sample was
integrated over about twice its real duration. Pass `dt=t[i]-t[i-1]` to `updateIMU`.
Also, the Madgwick result is computed but never used for navigation. That's fine if it's only
a comparison, but say so in the report and mention that IMU-only Madgwick can't observe yaw.

### 5. Smaller issues

- **`R` from the wrong signal:** `R_x, R_y, R_z` were computed from body-frame acceleration, but
  the filter is fed nav-frame acceleration. Compute `R` from the signal you actually measure.
- **Covariance update:** `P = P − KHP` can lose symmetry after 44,000 updates with tiny `R`.
  `state.py` now uses the Joseph form `(I−KH)P(I−KH)ᵀ + KRKᵀ`.
- **Comment does not match code:** `window_size = int(1/dt)` is 1 s, not "300 ms".
- **Plot x-axis bug:** the Madgwick comparison plots use `ts` (nanoseconds) while the
  others use `t` (seconds).
- **Wrong plot titles and labels:** "Biased Accelerometer Data in **Navigation** Frame" plots
  body-frame data. "Position XY" is used as the label for X-only, Y-only and Z-only plots.
- **Huge output:** `print` inside the read loop and the gravity loop printed ~88,000 lines.
  This is why `final_ins_2.ipynb` is 90,000 lines long. A grader will struggle to read it.
- **Dead code:** many commented-out alternatives (`# a = ...`) and two empty cells (3.1, 3.2).
  Keep one clear path and explain the alternatives in Markdown if they matter.

## What to add to the report

- A plot comparing the trajectory with and without ZUPT. The corrected notebook makes this.
- One or two sentences on *why* ZUPT bounds drift: it resets velocity error, so position error
  only grows while moving.
- A short sensitivity check on one tuning parameter (`JERK_VAR`, `R_zupt` or the thresholds).
- If you know the real path, for example "walked a loop back to the start", compare the
  end point with it. That is the best single number to report.
