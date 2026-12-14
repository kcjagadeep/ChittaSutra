<div align="center">

# ChittaSutra

### Train neural networks on a plain CPU, using only JavaScript, with zero dependencies.

*Chitta* (चित्त, mind / cortex) + *Sutra* (सूत्र, a minimal thread or formula)

![License: MIT](https://img.shields.io/badge/license-MIT-2dd4bf.svg)
![Dependencies: 0](https://img.shields.io/badge/dependencies-0-f59e0b.svg)
![Runtime: CPU only](https://img.shields.io/badge/runtime-CPU%20only-38bdf8.svg)
![Node 18+](https://img.shields.io/badge/node-%3E%3D18-a78bfa.svg)
![No GPU · No WASM · No native addons](https://img.shields.io/badge/GPU%20%C2%B7%20WASM%20%C2%B7%20C%2B%2B-none-fb7185.svg)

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
| Auditability | Millions of lines | **~2,000 lines** you can read in an afternoon |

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
- **Stable training at small batch sizes.** Fused, numerically stable softmax + cross-entropy, warmup + cosine LR decay, and global L2 gradient clipping.
- **Episodic memory.** A fixed-capacity ring buffer with dot-product softmax recall carries context across batches.

---

## Benchmarks

All numbers are CPU only, single-threaded JavaScript, no GPU.

| Workload | Config | Apple Silicon laptop (Node 22) | 2-vCPU cloud Linux VM (Node 22) |
| --- | --- | --- | --- |
| **MNIST-scale throughput** (60k train / 10k val, synthetic MNIST-shaped data) | `784 → 128 → 10`, Top-2 of 4 experts, batch 64, 170,954 params | **9,328 samples/s** · 6.43 s/epoch · ~1.1 min for 10 epochs | **5,587 samples/s** · 10.73 s/epoch · ~1.8 min for 10 epochs |
| **Test 01: 24×24 visual signal** (1,000 rows) | `FastCortexModel`, `32 → 128 → 576`, batch 16, 12 epochs | 212.9 steps/s · valMSE `0.929 → 0.093` | 125.4 steps/s · valMSE `0.929 → 0.093` |
| **Test 01: reference tape engine** | `CortexModel`, `32 → 64 → 576`, batch 16, 1,200 steps | 379.8 steps/s · valMSE `0.575 → 0.080` | n/a |

Reproduce on your own machine with `npm run verify:framework`.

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
│   └── index.js             # Public module exports
├── scripts/
│   └── verify-framework.mjs # Finite-difference grad checks, round-trip & 60k-sample benchmark
├── tests/
│   ├── test_01_visual_signal_24x24/  # 1,000-sample 24×24 visual signal regression test
│   └── test_02_mnist/                # Workspace for the real Hugging Face ylecun/mnist run
├── docs/screenshots/        # README images
├── off_grid_cortex_real_data_testbench.html  # Interactive in-browser CPU training testbench
├── package.json             # no dependencies
├── LICENSE
└── README.md
```

---

## Roadmap (research phase)

> 🔬 These items are still being researched and prototyped. Scope and timelines may change.

- [ ] Test 02: train on real MNIST (`ylecun/mnist`) and report true test accuracy
- [ ] Optional Web Worker / `worker_threads` data-parallel training across CPU cores
- [ ] Publish to npm as `chittasutra`
- [ ] Import the core engine into the testbench instead of keeping an inline copy

---

## License

Released under the [MIT License](LICENSE). © 2026 KC Jagadeep.
