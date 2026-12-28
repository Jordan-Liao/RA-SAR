# Paired factorial experiments

The main vehicle experiment evaluates three ResNet‑18 training seeds on 3,264
ATRNet-STAR chips from 32 held-out acquisition groups. The primary Top-1
interaction is +9.15 percentage points (95% group bootstrap CI 7.92 to 10.33).
Across the two prespecified protection checks, the estimates are +6.56 and
+9.02 points. In SAR-AIRcraft-1.0, both Top-1 interaction intervals span zero for
the fixed low- and high-backscatter donor bank.

- [Full report in Chinese](report.md) and [English manuscript text](manuscript_update.md)
- [Protocol](scripts/Server_Protocol_ZH.md), [vehicle audit](audit.json),
  and [historical aircraft table audit](aircraft_table_iii_audit.json)
- [Paper tables](figures/paper_tables.pdf), [paired inputs](figures/fig1_paper.pdf),
  [vehicle interactions](figures/fig2_grouped_interactions.pdf), and
  [aircraft interactions](figures/fig_aircraft_interactions.pdf)
- Vehicle logits and estimates for the [primary mask](scores_main.npz) ([CSV](estimates_main.csv)),
  [expanded mask](scores_box_union.npz) ([CSV](estimates_box_union.csv)),
  and [smoothed boundary](scores_smooth.npz) ([CSV](estimates_smooth.csv))
- Aircraft logits and estimates for [S150](aircraft_scores_150.npz) ([CSV](aircraft_estimates_150.csv))
  and [S188](aircraft_scores_188.npz) ([CSV](aircraft_estimates_188.csv))
- [Server reproduction guide](REPRODUCE.md), [environment](environment.json),
  and [published-file checksums](SHA256SUMS)

## S150 single-channel ablation

The [S150 supplement](s150_gray/) compares raw amplitude with the original
four-channel input using the same split and donors. It includes the paired
comparison, per-instance logits, run archive, and reproduction commands.

## Recompute the estimates

From this directory, with Python and NumPy installed:

```bash
sha256sum -c SHA256SUMS
python scripts/paired_factorial.py --self-test
out=$(mktemp -d)
for arm in main box_union smooth; do
  python scripts/paired_factorial.py "scores_${arm}.npz" \
    --out "$out/vehicle_${arm}.csv" --bootstrap 10000 --seed 20270111
  diff --strip-trailing-cr "estimates_${arm}.csv" "$out/vehicle_${arm}.csv"
done
for core in 150 188; do
  python scripts/paired_factorial.py "aircraft_scores_${core}.npz" \
    --out "$out/aircraft_${core}.csv" --bootstrap 10000 --seed 20270111
  diff --strip-trailing-cr "aircraft_estimates_${core}.csv" "$out/aircraft_${core}.csv"
done
```

If NumPy or the BLAS implementation differs, the last digits of floating-point
values can vary. The freeze files and the full server reproduction guide refer
to the original run directory, which also contains local data caches, example
arrays, and trained checkpoints. The vehicle freeze record lists the original
and published hashes for the renamed protocol documents. The `SHA256SUMS` list covers this published
directory.
