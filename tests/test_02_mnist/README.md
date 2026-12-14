# Test 02 — MNIST (`ylecun/mnist`)

Downloaded from Hugging Face (`https://huggingface.co/datasets/ylecun/mnist`) and stored here for the next Off-Grid Cortex JS training run.

## Stored Files
- `data/raw/train-00000-of-00001.parquet` (`15,561,616` bytes)
  - SHA-256: `f2c01285a9f89399335b00ee4e8d499dc4e46db5e39c74903ce5618d895eb3bf`
- `data/raw/test-00000-of-00001.parquet` (`2,595,890` bytes)
  - SHA-256: `d49fcf556ce25b002b302e318ce4a11098bbfe5d4499c3f35d7c72297c52374b`

## Next Step (When Ready to Train)
These files contain 28×28 grayscale digit images (`image`) and digit labels (`0–9`, `label`) in Parquet format (`PAR1`). When ready for Test 02 training, unpack them to raw/CSV/binary arrays for Node.js (`src/cortex-engine.js`) and train either:
- **Classification** (`784` pixel inputs → `10` digit classes), or
- **Conditional digit generation** (`10`-dim label + latent/condition → `784` 28×28 pixels).
