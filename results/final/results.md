# Results

| Sequence | Used for | Stereo + PnP: translation | rotation | + bundle adjustment: translation | rotation |
|---|---|---|---|---|---|
| 00 | development | 2.50 % | 1.064 | 1.51 % | 0.575 |
| 04 | development | 1.55 % | 0.641 | 0.96 % | 0.525 |
| 05 | development | 1.67 % | 0.812 | 1.05 % | 0.440 |
| 07 | development | 2.21 % | 1.528 | 1.41 % | 0.829 |
| 09 | **final test** | 2.38 % | 0.740 | 1.55 % | 0.517 |
| 10 | **final test** | 1.22 % | 0.813 | 1.00 % | 0.615 |

KITTI segment error over 100-800 m; rotation in deg/100m; lower is better. No ground
truth is used to estimate the paths. The same settings for every sequence: `configs/stereo.yaml`, `configs/stereo_ba.yaml`.
Made by `python scripts/results_table.py`.
