# Test 02: MNIST (`ylecun/mnist`)

ChittaSutra's first real-data benchmark: handwritten digit classification, trained on a laptop CPU in pure JavaScript with zero dependencies.

## Results (Apple Silicon Mac, Node 22, 1 thread, no GPU)

| Run | Model | Params | Best val acc | **Test acc** (one image at a time) | Training time | Throughput | Inference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `h256-e8` (selected) | 784 → 256 → Top-2 of 8 experts → 10 | 736,138 | 98.60% (epoch 14) | **98.32%** (9,832 / 10,000) | 4.9 min | 2,819 samples/s | 0.095 ms/image |
| `h256-e4` | 784 → 256 → Top-2 of 4 experts → 10 | 469,834 | 98.58% (epoch 11) | 98.46% (9,846 / 10,000) | 4.8 min | 2,841 samples/s | 0.092 ms/image |

Both runs used 15 epochs, batch 64, AdamW with lr 0.003 (100-step warmup, cosine decay to 0.0001) and weight decay 0.0005. The two runs trained at the same time, each on its own CPU core, inside the Claude desktop app's Linux VM on the Mac. Per-run reports are in `outputs/<run>/report.json` and `metrics.json`.

### Evaluation protocol

- The 60,000 training images are split into 55,000 for training and 5,000 for validation.
- The best epoch of each run, and the run to publish, are chosen on **validation accuracy only**. That is why `h256-e8` is the selected model, even though `h256-e4` scored slightly higher on the test set. The 0.14-point gap is about 14 images and within run-to-run noise.
- The 10,000-image test set is evaluated once at the end, **one image at a time**, exactly as the browser demo runs the model.

### Observations

- Training accuracy reaches 100% while validation levels off around 98.6%, so the model now overfits. Data augmentation (small shifts and rotations) or dropout are the obvious next steps.
- The router has learned to keep one expert always on and choose the second per image. A load-balancing term would spread work more evenly across experts.

## Reproduce

```bash
# 1. Put the Hugging Face Parquet files in data/raw/
#    https://huggingface.co/datasets/ylecun/mnist (mnist/train-00000-of-00001.parquet, mnist/test-00000-of-00001.parquet)

# 2. Convert with ChittaSutra's built-in readers
npm run test02:prepare

# 3. Train and evaluate (about 5 minutes on an Apple Silicon laptop)
npm run test02:train -- --hidden 256 --experts 8 --epochs 15 --name h256-e8
```

Long runs can be split into sessions: add `--max-seconds 600` to pause at the next epoch boundary after about 10 minutes, then run the same command again to resume. The result is bit-identical to an uninterrupted run. Use `--cpu-label "MacBook Air M2"` to record your exact machine in the report.

## Data files

| File | Size | SHA-256 |
| --- | --- | --- |
| `data/raw/train-00000-of-00001.parquet` | 15,561,616 bytes | `f2c01285a9f89399335b00ee4e8d499dc4e46db5e39c74903ce5618d895eb3bf` |
| `data/raw/test-00000-of-00001.parquet` | 2,595,890 bytes | `d49fcf556ce25b002b302e318ce4a11098bbfe5d4499c3f35d7c72297c52374b` |

The Parquet files, the converted `.ogcd` files and the large training outputs (`checkpoint.json`, `trainer-state.json`) are not stored in git. Published weights will be on Hugging Face.
