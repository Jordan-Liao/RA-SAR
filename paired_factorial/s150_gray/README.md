# S150 single-channel ablation

We trained three single-channel ResNet-18 models on the same SAR-AIRcraft-1.0
Protocol B split as the four-channel S150 reference. The six test views use the
same 1,300 aircraft instances, 385 source scenes and 770 donor scenes. The
single channel is the original amplitude channel from the four-channel input.

| Top-1 interaction | Estimate in percentage points | 95% scene bootstrap CI |
|---|---:|---:|
| Single channel | +1.889 | [0.966, 2.844] |
| Four channels | +0.581 | [−0.081, 1.240] |
| Single minus four | +1.308 | [0.236, 2.409] |

The difference primarily comes from floating-point gain. The rounding
component of the difference has an interval spanning zero. Seed-level
differences were +1.67, −1.08 and +3.33 points. The reported intervals use
10,000 paired draws of receiver scenes and condition on the trained models
and fixed donors.

- [Analysis in Chinese](analysis_s150.md) and [full summary](summary_s150.md)
- [Paired estimates by seed (CSV)](comparison_s150.csv), [single-channel logits (NPZ)](aircraft_scores_150.npz),
  and [independent verification (JSON)](verification_s150.json)
- [Complete result archive](S150_gray_results.zip), [runnable experiment](run_s150_gray.zip),
  and [reproduction commands](REPRODUCE.md)
