| mode | controller | n | RMS error [mm] | lag [ms] | settle [s] | overshoot [mm] | |u| RMS [cm/s] | roughness [cm/s²] | saturated [%] |
|---|---|---|---|---|---|---|---|---|---|
| circle 3 cm/s (limit 5) | P (raw) | 5 | 6.02 ± 0.02 | 200.00 ± 0.00 | – | – | 3.10 ± 0.02 | 33.76 ± 2.45 | 1.41 ± 0.58 |
| circle 3 cm/s (limit 5) | LQR (raw) | 5 | 2.13 ± 0.07 | 55.00 ± 10.00 | – | – | 3.60 ± 0.01 | 101.56 ± 1.57 | 13.17 ± 0.75 |
| circle 3 cm/s (limit 5) | LQR + Kalman | 5 | 1.57 ± 0.12 | 25.00 ± 0.00 | – | – | 3.33 ± 0.04 | 54.44 ± 3.61 | 3.83 ± 1.59 |
| circle 6 cm/s (limit 8) | P (raw) | 5 | 12.13 ± 0.04 | 200.00 ± 0.00 | – | – | 6.19 ± 0.02 | 43.09 ± 4.34 | 1.55 ± 0.72 |
| circle 6 cm/s (limit 8) | LQR (raw) | 5 | 5.17 ± 0.20 | 75.00 ± 0.00 | – | – | 6.74 ± 0.04 | 124.71 ± 6.36 | 20.01 ± 2.90 |
| circle 6 cm/s (limit 8) | LQR + Kalman | 5 | 4.62 ± 0.09 | 50.00 ± 0.00 | – | – | 6.66 ± 0.04 | 65.58 ± 7.26 | 8.16 ± 2.27 |
| 8 cm jumps (limit 5) | P (raw) | 5 | 30.91 ± 0.26 | – | 1.72 ± 0.01 | 2.95 ± 0.15 | 3.28 ± 0.02 | 27.01 ± 2.26 | 39.65 ± 0.42 |
| 8 cm jumps (limit 5) | LQR (raw) | 5 | 30.44 ± 0.32 | – | 1.82 ± 0.02 | 0.53 ± 0.20 | 3.42 ± 0.02 | 88.68 ± 3.33 | 37.82 ± 0.87 |
| 8 cm jumps (limit 5) | LQR + Kalman | 5 | 30.64 ± 0.37 | – | 1.83 ± 0.04 | 0.26 ± 0.11 | 3.18 ± 0.04 | 46.07 ± 4.47 | 35.80 ± 0.90 |

45 runs, faults: 0, lost-cube ticks: 0. Programmed cube with synthetic camera measurements (46 fps, 18 ms latency, noise + glitches) on the real Gen3 Lite; error vs the TRUE cube position.
