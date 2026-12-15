<div align="center">

# ChittaSutra

### Train neural networks on a plain CPU, using only JavaScript, with zero dependencies.

*Chitta* (चित्त, mind / cortex) + *Sutra* (सूत्र, a minimal thread or formula)

![License: MIT](https://img.shields.io/badge/license-MIT-2dd4bf.svg)
![Dependencies: 0](https://img.shields.io/badge/dependencies-0-f59e0b.svg)
![Runtime: CPU only](https://img.shields.io/badge/runtime-CPU%20only-38bdf8.svg)
![Node 18+](https://img.shields.io/badge/node-%3E%3D18-a78bfa.svg)
![No GPU · No WASM · No native addons](https://img.shields.io/badge/GPU%20%C2%B7%20WASM%20%C2%B7%20C%2B%2B-none-fb7185.svg)

**[Try the live demo: draw a digit, and a ChittaSutra model reads it in your browser →](https://kcjagadeep.github.io/ChittaSutra/)**

<img src="docs/screenshots/testbench-training.png" alt="ChittaSutra browser testbench training a Top-2-of-4 Mixture-of-Experts model live on CPU" width="100%">

</div>

---

## Why ChittaSutra?

Most ML tooling assumes a GPU, a Python stack, CUDA drivers and gigabytes of dependencies. ChittaSutra starts from the other end:

| | Typical stack | **ChittaSutra** |
| --- | --- | --- |
| Hardware | NVIDIA GPU + CUDA | **Any CPU**, including laptops, Raspberry Pi-class boards and old machines |
| Install | `pip install` → hundreds of MB | **Nothing to install.** `npm ls` shows `(empty)` |
| Runtime | Python + native libs | **Pure ES modules** in Node.js *or* the browser |
| Native code | C++ / CUDA / WASM | **None.** Just `Float32Array` and plain loops |
| Auditability | Millions of lines | **~3,300 lines** you can read in a day |

You can train, checkpoint and evaluate a sparse Mixture-of-Experts model with `node` and nothing else. It works offline and in air-gapped environments, with no build step.

---

## Zero dependencies, verified

<img src="docs/screenshots/cpu-benchmark.png" alt="npm ls shows an empty dependency tree; verify:framework passes gradient checks and a 60k-sample CPU benchmark" width="100%">

- **`package.json` has no `dependencies` and no `devDependencies`.** The only imports are Node built-ins (`node:fs`, `node:path`). The training core in `src/fast-ops.js` and `src/fast-cortex.js` imports nothing at all, so it runs unchanged in the browser.
- **Correctness is checked, not assumed.** `verify:framework` compares every analytic gradient against central finite differences for both MSE regression and softmax cross-entropy classification.

---

## CPU-first by design

ChittaSutra is built around how CPUs actually run fast, not around porting a GPU design:

- **Zero-allocation hot loop.** Every forward and backward buffer is pre-allocated once in a `Workspace`. A training step allocates no memory, so the garbage collector never pauses training.
- **Cache-friendly linear algebra.** Row-major `i-p-j` matmul and stride-1 backward kernels keep the inner loop on contiguous memory. Kernels skip zero activations after ReLU automatically.
- **Sparse compute with Top-K Mixture-of-Experts.** A router picks the best `K` of `N` experts (`K = 1..4`) per sample. Only those experts run, and with `FastAdamW` sparse updates only those experts' weights are updated. You get more model capacity without spending more CPU per step.
- **Compact data path.** The `.ogcd` binary dataset format stores samples as `Uint8Array` and normalizes them to `Float32Array` on the fly. That uses a quarter of the memory of float storage and loads faster than CSV.
- **Pause and resume.** Training state (weights, AdamW moments, data order) is saved at epoch boundaries, so a long run can be split across sessions with bit-identical results.
- **Stable training at small batch sizes.** Fused, numerically stable softmax + cross-entropy, warmup + cosine LR decay, and global L2 gradient clipping.
- **Episodic memory.** A fixed-capacity ring buffer with dot-product softmax recall carries context across batches.

---

## Benchmarks

All numbers are CPU only, single-threaded JavaScript, no GPU.

| Workload | Config | Apple Silicon laptop (Node 22) | 2-vCPU cloud Linux VM (Node 22) |
| --- | --- | --- | --- |
| **Test 02: real MNIST** (55k train / 5k val / 10k test, `ylecun/mnist`) | `784 → 256 → 10`, Top-2 of 8 experts, batch 64, 15 epochs, 736,138 params | **98.32% test accuracy** · trained in 4.9 min · 2,819 samples/s · 0.095 ms per image | n/a |
| **MNIST-scale throughput** (60k train / 10k val, synthetic MNIST-shaped data) | `784 → 128 → 10`, Top-2 of 4 experts, batch 64, 170,954 params | **9,328 samples/s** · 6.43 s/epoch · ~1.1 min for 10 epochs | **5,587 samples/s** · 10.73 s/epoch · ~1.8 min for 10 epochs |
| **Test 01: 24×24 visual signal** (1,000 rows) | `FastCortexModel`, `32 → 128 → 576`, batch 16, 12 epochs | 212.9 steps/s · valMSE `0.929 → 0.093` | 125.4 steps/s · valMSE `0.929 → 0.093` |
| **Test 01: reference tape engine** | `CortexModel`, `32 → 64 → 576`, batch 16, 1,200 steps | 379.8 steps/s · valMSE `0.575 → 0.080` | n/a |

Reproduce on your own machine with `npm run verify:framework`.

---

## Zero-dependency data I/O

Real datasets usually arrive as Parquet files full of PNG images, which normally means installing Python, `pyarrow` and Pillow. ChittaSutra reads them with its own pure-JavaScript decoders, built only on `node:zlib`:

- **Parquet reader:** Thrift footer, Snappy/GZIP/Brotli/ZSTD pages, dictionary and RLE encodings, nullable and nested columns
- **PNG decoder:** every standard colour type and bit depth, plus grayscale conversion and resizing
- **Image dataset converter:** Hugging Face-style `image` + `label` Parquet → `CortexDataset` or `.ogcd`, with a CLI

```bash
npm run data:inspect -- train-00000-of-00001.parquet
npm run data:convert -- --input train.parquet --output train.ogcd
```

On MNIST it converts all 70,000 images in about 1.5 seconds, and every pixel and label matches `pyarrow` + Pillow exactly. See [docs/io.md](docs/io.md) for the full API.

---

## Draw-a-digit demo

**Live: [kcjagadeep.github.io/ChittaSutra](https://kcjagadeep.github.io/ChittaSutra/)** (the [training testbench](https://kcjagadeep.github.io/ChittaSutra/testbench.html) is there too). It is rebuilt and published by GitHub Actions on every push to `main`, after the tests pass.

To run it locally, run `npm run demo:build`, then open `demo/mnist/index.html` straight from disk (no server needed): draw a digit and the Test 02 model (98.32% on MNIST) recognises it in your browser in a fraction of a millisecond, showing its confidence for every digit, the 28×28 image it sees and which experts it used.

Trained models leave ChittaSutra as standard **safetensors** files and run anywhere JavaScript runs, with the same zero-dependency rule:

```js
import { CortexClassifier, mnistNormalize } from './src/index.js';

const clf = CortexClassifier.fromSafetensors(bytes);   // e.g. models/chittasutra-mnist/model.safetensors
const x = mnistNormalize(grayPixels, width, height);    // any-size drawing → MNIST-style 28×28
clf.predict(x);                                         // { label, probs, logits, experts }
```

```bash
npm run test02:export   # checkpoint.json → models/chittasutra-mnist/model.safetensors + config.json
npm run demo:build      # rebuilds demo/mnist/index.html (add -- --external to load the weights from a file)
```

The browser engine (`src/inference/`) and the safetensors module use no Node APIs. A test checks that the exported model gives the same outputs as the training model, and it scores the same 9,832 / 10,000 on MNIST.

---

## Interactive browser testbench

Open `off_grid_cortex_real_data_testbench.html` directly in a browser. There's no server or build step. You can train a Top-K MoE model live on your CPU and watch:

- train vs. held-out validation loss in real time
- throughput (samples/s) and per-batch latency
- which "brain lobe" experts the router activates, and their gate weights
- a validation sample's 24×24 target next to the model's prediction
- working-memory slots filling up

You can train on the built-in 1,000-sample set, on your own PNG/JPG/WebP images (downscaled to 24×24 grayscale), or on pasted or uploaded CSV data.

<img src="docs/screenshots/testbench-full.png" alt="Full testbench: model and batch controls, data sources, expert routing telemetry and loss chart" width="100%">

> The testbench's training engine is inline JavaScript. The page loads Tailwind CSS and Google Fonts from a CDN for styling only.

---

## Quickstart

Requires **Node.js 18+**. There is no `npm install` step because there is nothing to install.

```bash
git clone https://github.com/kcjagadeep/ChittaSutra.git
cd ChittaSutra

# 1. Gradient checks + .ogcd round-trip + 60k-sample CPU benchmark
npm run verify:framework

# 2. Test 01: 24×24 visual signal regression
npm run test01:gen     # generates the 1,000-row CSV (seeded, byte-for-byte reproducible)
npm run test01:verify  # checks rows/cols, bounds, variance and regime split
npm run test01:train   # trains, saves a checkpoint, reloads and re-verifies it

# 3. Test 02: real MNIST (place the ylecun/mnist Parquet files in tests/test_02_mnist/data/raw/)
npm run test02:prepare # Parquet → .ogcd with the built-in readers

# 4. I/O unit tests
npm run test:io
```

### Minimal code example

```js
import { CpuTrainer, FastCortexModel, CortexDataset, createPrng } from './src/index.js';

const model = new FastCortexModel(
  { inputDim: 784, hiddenDim: 128, outputDim: 10, numExperts: 4, topK: 2, useMemory: false },
  createPrng(42)
);

const trainer = new CpuTrainer({
  model,
  trainData, // CortexDataset instance
  valData,   // CortexDataset instance
  batchSize: 64,
  epochs: 10,
  lr: 0.003
});

const { summary } = trainer.fit({
  checkpointPath: 'outputs/model.json',
  metricsPath: 'outputs/metrics.json'
});
```

---

## Project structure

```text
ChittaSutra/
├── src/
│   ├── fast-ops.js          # Zero-allocation matmul, backward, ReLU, Softmax-CE, MSE, grad clip
│   ├── fast-cortex.js       # FastCortexModel (Top-K MoE + episodic memory) & FastAdamW
│   ├── dataset-loader.js    # CortexDataset, .ogcd binary pack format, CSV loader
│   ├── trainer.js           # CpuTrainer (warmup + cosine LR, validation, checkpointing)
│   ├── cortex-engine.js     # Tape-based reference engine & CSV loader
│   ├── io/                  # Zero-dependency readers: parquet, snappy, thrift-compact, png
│   ├── datasets/            # image-parquet: Parquet image datasets → CortexDataset / .ogcd
│   ├── inference/           # Browser-safe CortexClassifier + MNIST-style digit preprocessing
│   ├── metrics.js           # Per-sample accuracy, confusion matrix, latency
│   └── index.js             # Public module exports
├── scripts/
│   ├── verify-framework.mjs # Finite-difference grad checks, round-trip & 60k-sample benchmark
│   ├── parquet-to-ogcd.mjs  # CLI: inspect Parquet files, convert image datasets to .ogcd
│   ├── export-safetensors.mjs # CLI: checkpoint → model.safetensors + config.json
│   └── build-mnist-demo.mjs # Builds the draw-a-digit demo page
├── tests/
│   ├── io/                           # Unit tests for the data I/O modules
│   ├── test_01_visual_signal_24x24/  # 1,000-sample 24×24 visual signal regression test
│   └── test_02_mnist/                # Workspace for the real Hugging Face ylecun/mnist run
├── demo/mnist/              # Draw-a-digit demo: template + samples; `npm run demo:build` makes index.html
├── models/chittasutra-mnist/ # Published Test 02 weights (safetensors) + config.json
├── docs/
│   ├── io.md                # Data I/O API guide
│   └── screenshots/         # README images
├── off_grid_cortex_real_data_testbench.html  # Interactive in-browser CPU training testbench
├── package.json             # no dependencies
├── LICENSE
└── README.md
```

---

## Roadmap (research phase)

> 🔬 These items are still being researched and prototyped. Scope and timelines may change.

- [x] Test 02: train on real MNIST (`ylecun/mnist`) and report true test accuracy: **98.32%** ([details](tests/test_02_mnist/README.md))
- [x] Draw-a-digit browser demo running the MNIST model with zero dependencies
- [ ] Publish the MNIST model and demo on Hugging Face
- [ ] Optional Web Worker / `worker_threads` data-parallel training across CPU cores
- [ ] Publish to npm as `chittasutra`
- [ ] Import the core engine into the testbench instead of keeping an inline copy

---

## License

Released under the [MIT License](LICENSE). © 2026 KC Jagadeep.
