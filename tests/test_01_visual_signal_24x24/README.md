# Test 01 — 24×24 Visual Signal (`test_01_visual_signal_24x24`)

Self-contained archive of the first Off-Grid Cortex JS mini-batch CPU test.

## Contents
- `data/cortex_1000_visual_signal.csv` — 1,000 headerless rows × 608 columns (`32` geometry/regime features + `576` 24×24 grayscale pixels in `[0, 1]`) across 4 visual families (Gaussian Spot, Tilted Stripe Wave, Ring / Annulus, Quadrant / Checker).
- `scripts/generate-cortex-csv.mjs` — Deterministic CSV dataset generator.
- `scripts/verify-cortex-csv.mjs` — Dataset shape, bounds, variance, and split-balance checker.
- `scripts/train-cortex-csv.mjs` — Trains `CortexModel(32, 64, 576, 4)` (`topK = 2`, `batchSize = 16`, `1,200` steps) via `../../../src/cortex-engine.js`.
- `outputs/cortex_model_checkpoint.json` — Saved best validation checkpoint (`valMSE = 0.080118` at step `900`).
- `outputs/training_metrics.json` — Loss curve, runtime (`373.1 steps/sec`), and per-regime validation MSE.
- `outputs/val_predictions_sample.json` — Held-out target vs. predicted 24×24 samples for all 4 families.

## Re-run Commands (from workspace root)
```bash
npm run test01:gen
npm run test01:verify
npm run test01:train
```
