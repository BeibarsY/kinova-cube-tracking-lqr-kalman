# Kinova Gen3 Lite Cube Tracking: Delay-Aware LQR with Kalman Filtering

**Author:** Beibars Ybraiakhyn — Master's in Robotics, Nazarbayev University  
**Course:** ROBT 615 Optimal Control and Estimation (Fall 2026), Instructor: Prof. Ton Duc Do

A Kinova Gen3 Lite arm keeps its gripper above a red cube that is moved around a table. A side ZED
camera detects the cube, and the arm is driven with Cartesian velocity (twist) commands at 40 Hz.
Height is held constant, so x and y are the only controlled axes.

Three controllers are compared:

| controller | description |
|---|---|
| **P (raw)** | proportional control on the raw camera detections (Kp = 6) |
| **LQR (raw)** | discrete LQR on an identified plant model with input delay, plus velocity feedforward, using raw detections |
| **LQR + Kalman** | the same LQR, with the cube state (position + velocity) taken from a constant-velocity Kalman filter that compensates for the camera delay |

![Tracking error by method](data/media/final/fig1_rms.png)

## Results

Each controller was run 3 modes × 5 repetitions on the real robot, 45 runs in total. The robot
followed a programmed cube: an exact trajectory, with synthetic detections that reproduce the real
camera (46 fps, 18 ms latency, noise, glitches). Error is measured against the true cube position.
There were no faults and the cube was never lost.

| mode | P (Kp = 6) | LQR, raw data | LQR + Kalman |
|---|---|---|---|
| circle 3 cm/s | 6.0 mm, lag 200 ms | 2.1 mm, 55 ms | **1.6 mm, 25 ms** |
| circle 6 cm/s | 12.1 mm, 200 ms | 5.2 mm, 75 ms | **4.6 mm, 50 ms** |
| 8 cm step | settle 1.72 s, overshoot 2.9 mm | 1.82 s, 0.5 mm | 1.83 s, **0.3 mm** |
| command roughness | 34–43 cm/s² | 102–125 cm/s² | 54–66 cm/s² |

The full table (mean ± spread) is in [`data/media/final/table_stage5.md`](data/media/final/table_stage5.md).

Main findings:

1. Velocity feedforward in the LQR cuts the tracking lag from 200 ms to 25–50 ms and reduces the error by a factor of 2.5–4 compared with P.
2. Compared with LQR on raw data, the Kalman filter halves command roughness and also lowers the error.
3. On steps, all three controllers are limited by the speed cap. A constrained MPC would be the natural next step; it was not part of this project.

Simulations on the identified model matched the real robot to within about 0.5 mm.

| | |
|---|---|
| ![Circle 6 cm/s](data/media/final/fig2_circle6.png) | ![8 cm step](data/media/final/fig3_step.png) |
| ![Accuracy vs smoothness](data/media/final/fig4_tradeoff.png) | ![Model identification](data/media/final/fig0_model_identification.png) |

Real-cube demo (hand-moved cube, ZED view cropped to the table):

| P | LQR raw | LQR + Kalman |
|---|---|---|
| ![P](data/media/final/shots/demo_P_08s_crop.jpg) | ![LQR raw](data/media/final/shots/demo_LQR_raw_08s_crop.jpg) | ![LQR KF](data/media/final/shots/demo_LQR_KF_08s_crop.jpg) |

**Videos** (real robot, ~30 s each): [main side-by-side demo of the 3 methods](https://github.com/BeibarsY/kinova-cube-tracking-lqr-kalman/releases/download/v1.0/demo_3methods.mp4); all videos (ZED, wrist camera, tracker window) are in the [v1.0 release](https://github.com/BeibarsY/kinova-cube-tracking-lqr-kalman/releases/tag/v1.0).

The full report is in [`robt615_report_overleaf-1.pdf`](robt615_report_overleaf-1.pdf).

## Project stages

| stage | what | key files |
|---|---|---|
| 0 | Communication rate: feedback over UDP at ~800 Hz, twist over TCP at 40 Hz, giving Ts = 25 ms | `scripts/stage0_*.py` |
| 1 | ZED pixel → robot base homography, with ground truth from a calibrated wrist camera (1.4 mm leave-one-out RMS) | `scripts/calib_*.py`, `scripts/auto_calib.py`, `config/homography.yaml` |
| 2 | Plant identification: first-order-plus-dead-time model per axis from a chirp (x: τ 126 ms, L 58 ms; y: τ 177 ms, L 63 ms); camera delay | `scripts/stage2_*.py`, `config/plant_model.yaml`, `config/camera_delay.yaml` |
| 3 | Constant-velocity Kalman filter with delay compensation, outlier gating and spike rejection | `robt615/kalman.py`, `scripts/stage3_*.py`, `config/kalman.yaml` |
| 4 | Delay-augmented DLQR, state observer and velocity feedforward; designed and tuned in simulation | `robt615/control.py`, `robt615/sim.py`, `scripts/stage4_*.py`, `config/lqr.yaml` |
| 5 | Experiments on the real robot (45-run series + real-cube demos) and their analysis | `scripts/track.py`, `scripts/stage5_*.py`, `data/stage5/` |

## Repository layout

```
robt615/        library: Kortex I/O, vision (detector + homography), Kalman filter,
                controllers, simulator, safety box, trajectories
scripts/        stage scripts, the real-time tracker (track.py), series runner, analysis, figures
config/         calibration, identified model, KF/LQR parameters, workspace limits, poses
data/ident      identification data      data/kalman  KF tuning data
data/sim        simulation results       data/stage5  series plans and results
data/media      figures, cropped demo shots, sim-vs-real comparisons
logs/           console logs of calibration / identification / setup runs
```

Not included because of size or privacy: raw run logs (`data/runs`, ~500 MB), calibration images
and uncropped camera frames. Videos are attached to the [v1.0 release](https://github.com/BeibarsY/kinova-cube-tracking-lqr-kalman/releases/tag/v1.0).

## Running

Requirements: Python 3.12, `numpy`, `scipy`, `opencv-python`, `matplotlib`, `pyyaml`, `pillow`,
and the Kinova Kortex Python API (`kortex_api` 2.6.0 wheel from Kinova; it is not on PyPI). The robot
is reached at `192.168.1.10` (default credentials). The ZED is used as a plain UVC camera.

Dry run with a virtual robot (identified model, no robot connection):

```bash
python scripts/track.py --virtual --controller lqr_kf --emax 8 --mode slow --guide circle
python scripts/track.py --virtual --vcube circle6 --controller lqr_kf --emax 8 --autostart
```

On the real robot (motion must be confirmed explicitly):

```bash
python scripts/track.py --controller lqr_kf --emax 8 --mode slow --i-confirm-motion
python scripts/stage5_series.py --series s5 --reps 5 --i-confirm-motion   # resumable
python scripts/stage5_analyze.py _s5_          # metrics + table from data/runs/*_s5_*
```

Built-in safety: workspace box with lookahead, speed limit, stop when the cube is lost,
watchdogs on joint speed, feedback age and loop period, and `Space` to stop. `Stop()` is sent on
every exit path.

## License

Course project, provided as is for reference.
