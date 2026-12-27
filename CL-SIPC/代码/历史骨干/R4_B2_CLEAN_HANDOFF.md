# R4 B2 clean 40.09% — provenance handoff (verified 2026-10-28T12:55:58.826684+08:00)

- archive: `/myfile/projects/SAR40/EXEC_RESULTS/R4_B2_CLEAN` (H100) / `F:\sar_working\experiments\SAR40_R4_B2_CLEAN_20261028` (local mirror); `sha256sum -c SHA256SUMS` = OK (10/10)
- SHA256SUMS self SHA256: `77aa1f5fb667e6e7bc119b5ab72f68ab74c536847e46d2a73ad32588936d6e80`
- independent verification (W9, read-only, no target read): `EXEC_RESULTS/R4_B2_CLEAN_INDEPENDENT_VERIFICATION.json` (PASS)
- numbers: factory **41.35%** / urban **40.04%** / woodland **38.87%**; mean(U,W) **39.46%**; mean(F,U,W) **40.09%**
  (full 19,584 train / 60 epochs / select_on=none / fixed ep60 / training target eval=0)
- runner `EOC_S_djk_r4_bridge_v2.py` SHA `a209260d…`; B2_result.json `2642f277…`; verification json `e8e10bc6…`
- checkpoint declared `bridge_old98_s327632934_last.pth` SHA `9184a3a37a91b06e87f1111243c822be647a4e07a79756f93363bfb640842f53` (263,503,918 B)
  — **file missing** (historical /tmp path gone) → **PROVENANCE-ONLY, cannot eval**
- policy: Lead final decision — R4 uses B2 clean 40.09 provenance; no retrain, no target read, no eval;
  R4 attempt2 killed by Lead before any target read; R11 untouched
- tonight's materials: B2 40.09 + HDANet 31.52 best / 29.94±1.89 + D 19.75 + INVARIANCE(identity/gamma/gain)
