# Results

**Whole path:** RMS position error after the best rigid fit.

| Sequence | Used for | Stereo + PnP | + bundle adjustment | + loop closure (SLAM) |
|---|---|---|---|---|
| 00 | development | 28.53 m | 10.52 m | 2.26 m |
| 04 | development | 1.66 m | 0.81 m | 0.81 m |
| 05 | development | 9.91 m | 4.17 m | 1.17 m |
| 07 | development | 5.11 m | 2.50 m | 0.69 m |
| 09 | **final test** | 14.99 m | 6.90 m | 2.91 m |
| 10 | **final test** | 3.01 m | 2.19 m | 2.19 m |

**KITTI segment error:** translation, then rotation in deg/100m, over 100-800 m.

| Sequence | Used for | Stereo + PnP | + bundle adjustment | + loop closure (SLAM) |
|---|---|---|---|---|
| 00 | development | 2.50 %, 1.064 | 1.51 %, 0.575 | 1.04 %, 0.432 |
| 04 | development | 1.55 %, 0.641 | 0.96 %, 0.525 | 0.96 %, 0.525 |
| 05 | development | 1.67 %, 0.812 | 1.05 %, 0.440 | 0.60 %, 0.283 |
| 07 | development | 2.21 %, 1.528 | 1.41 %, 0.829 | 0.66 %, 0.419 |
| 09 | **final test** | 2.38 %, 0.740 | 1.55 %, 0.517 | 1.42 %, 0.472 |
| 10 | **final test** | 1.22 %, 0.813 | 1.00 %, 0.615 | 1.00 %, 0.615 |

Lower is better. No ground truth is used to estimate the paths. The same settings for
every sequence: `configs/stereo.yaml`, `configs/stereo_ba.yaml`, `configs/stereo_slam.yaml`.
Made by `python scripts/results_table.py`.
