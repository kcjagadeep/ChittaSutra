import fs from 'node:fs';

/**
 * Contiguous Float32Array tensor with optional gradient buffer.
 */
export class Tensor {
  /**
   * @param {Float32Array} data
   * @param {number[]} shape
   * @param {{ requiresGrad?: boolean, grad?: Float32Array }} [opts]
   */
  constructor(data, shape, opts = {}) {
    if (!(data instanceof Float32Array)) {
      throw new TypeError('Tensor data must be a Float32Array');
    }
    this.data = data;
    this.shape = shape;
    this.requiresGrad = Boolean(opts.requiresGrad);
    this.grad = this.requiresGrad
      ? (opts.grad instanceof Float32Array ? opts.grad : new Float32Array(data.length))
      : null;
  }

  /**
   * Creates a Gaussian-initialized Tensor using an optional PRNG.
   * @param {number[]} shape
   * @param {number} [scale=0.15]
   * @param {boolean} [requiresGrad=false]
   * @param {() => number} [rng=Math.random]
   * @returns {Tensor}
   */
  static randn(shape, scale = 0.15, requiresGrad = false, rng = Math.random) {
    const len = shape.reduce((a, b) => a * b, 1);
    const buf = new Float32Array(len);
    for (let i = 0; i < len; i += 2) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      const mag = scale * Math.sqrt(-2.0 * Math.log(u1));
      buf[i] = mag * Math.cos(2.0 * Math.PI * u2);
      if (i + 1 < len) {
        buf[i + 1] = mag * Math.sin(2.0 * Math.PI * u2);
      }
    }
    return new Tensor(buf, shape, { requiresGrad });
  }

  /**
   * Creates a zero-filled Tensor.
   * @param {number[]} shape
   * @param {boolean} [requiresGrad=false]
   * @returns {Tensor}
   */
  static zeros(shape, requiresGrad = false) {
    const len = shape.reduce((a, b) => a * b, 1);
    return new Tensor(new Float32Array(len), shape, { requiresGrad });
  }

  zeroGrad() {
    if (this.grad) this.grad.fill(0);
  }
}

/**
 * Reverse-mode autograd tape storing backward closures per forward step.
 */
export class AutogradTape {
  constructor() {
    /** @type {Array<() => void>} */
    this.fns = [];
  }

  clear() {
    this.fns.length = 0;
  }

  /** @param {() => void} fn */
  record(fn) {
    this.fns.push(fn);
  }

  backward() {
    for (let i = this.fns.length - 1; i >= 0; i--) {
      this.fns[i]();
    }
  }
}

/**
 * Element-wise tensor addition.
 * @param {AutogradTape} tape
 * @param {Tensor} a
 * @param {Tensor} b
 * @returns {Tensor}
 */
export function addTensor(tape, a, b) {
  const n = a.data.length;
  const outData = new Float32Array(n);
  const ad = a.data;
  const bd = b.data;
  for (let i = 0; i < n; i++) outData[i] = ad[i] + bd[i];

  const requiresGrad = a.requiresGrad || b.requiresGrad;
  const out = new Tensor(outData, a.shape.slice(), { requiresGrad });
  if (requiresGrad) {
    tape.record(() => {
      if (!out.grad) return;
      if (a.requiresGrad && a.grad) {
        for (let i = 0; i < n; i++) a.grad[i] += out.grad[i];
      }
      if (b.requiresGrad && b.grad) {
        for (let i = 0; i < n; i++) b.grad[i] += out.grad[i];
      }
    });
  }
  return out;
}

/**
 * Row-major matrix multiply: A [m x k] @ B [k x n] -> C [m x n].
 * @param {AutogradTape} tape
 * @param {Tensor} a
 * @param {number} m
 * @param {number} k
 * @param {Tensor} b
 * @param {number} n
 * @returns {Tensor}
 */
export function matmulTensor(tape, a, m, k, b, n) {
  const cData = new Float32Array(m * n);
  const ad = a.data;
  const bd = b.data;

  for (let i = 0; i < m; i++) {
    const aRow = i * k;
    const cRow = i * n;
    for (let p = 0; p < k; p++) {
      const av = ad[aRow + p];
      if (av === 0) continue;
      const bRow = p * n;
      for (let j = 0; j < n; j++) {
        cData[cRow + j] += av * bd[bRow + j];
      }
    }
  }

  const requiresGrad = a.requiresGrad || b.requiresGrad;
  const out = new Tensor(cData, [m, n], { requiresGrad });

  if (requiresGrad) {
    tape.record(() => {
      if (!out.grad) return;
      const og = out.grad;
      if (a.requiresGrad && a.grad) {
        for (let i = 0; i < m; i++) {
          const aRow = i * k;
          const cRow = i * n;
          for (let p = 0; p < k; p++) {
            let sum = 0;
            const bRow = p * n;
            for (let j = 0; j < n; j++) {
              sum += og[cRow + j] * bd[bRow + j];
            }
            a.grad[aRow + p] += sum;
          }
        }
      }
      if (b.requiresGrad && b.grad) {
        for (let p = 0; p < k; p++) {
          const bRow = p * n;
          for (let j = 0; j < n; j++) {
            let sum = 0;
            for (let i = 0; i < m; i++) {
              sum += ad[i * k + p] * og[i * n + j];
            }
            b.grad[bRow + j] += sum;
          }
        }
      }
    });
  }
  return out;
}

/**
 * ReLU activation.
 * @param {AutogradTape} tape
 * @param {Tensor} x
 * @returns {Tensor}
 */
export function reluTensor(tape, x) {
  const n = x.data.length;
  const outData = new Float32Array(n);
  const xd = x.data;
  for (let i = 0; i < n; i++) outData[i] = xd[i] > 0 ? xd[i] : 0;

  const out = new Tensor(outData, x.shape.slice(), { requiresGrad: x.requiresGrad });
  if (x.requiresGrad) {
    tape.record(() => {
      if (!out.grad || !x.grad) return;
      for (let i = 0; i < n; i++) {
        if (xd[i] > 0) x.grad[i] += out.grad[i];
      }
    });
  }
  return out;
}

/**
 * Scalar multiplication on a Tensor.
 * @param {AutogradTape} tape
 * @param {Tensor} x
 * @param {number} factor
 * @returns {Tensor}
 */
export function scaleTensor(tape, x, factor) {
  const n = x.data.length;
  const outData = new Float32Array(n);
  const xd = x.data;
  for (let i = 0; i < n; i++) outData[i] = xd[i] * factor;

  const out = new Tensor(outData, x.shape.slice(), { requiresGrad: x.requiresGrad });
  if (x.requiresGrad) {
    tape.record(() => {
      if (!out.grad || !x.grad) return;
      for (let i = 0; i < n; i++) x.grad[i] += out.grad[i] * factor;
    });
  }
  return out;
}

/**
 * Mean squared error loss over [B * outDim] prediction vs target buffer.
 * @param {AutogradTape} tape
 * @param {Tensor} pred
 * @param {Float32Array} target
 * @param {number} len
 * @returns {Tensor}
 */
export function mseLossTensor(tape, pred, target, len) {
  let sqSum = 0;
  const pd = pred.data;
  for (let i = 0; i < len; i++) {
    const diff = pd[i] - target[i];
    sqSum += diff * diff;
  }
  const meanLoss = sqSum / Math.max(1, len);
  const loss = new Tensor(new Float32Array([meanLoss]), [1], { requiresGrad: pred.requiresGrad });
  if (loss.grad) loss.grad[0] = 1;

  if (pred.requiresGrad) {
    tape.record(() => {
      if (!pred.grad || !loss.grad) return;
      const gScale = (2 / Math.max(1, len)) * loss.grad[0];
      for (let i = 0; i < len; i++) {
        pred.grad[i] += gScale * (pd[i] - target[i]);
      }
    });
  }
  return loss;
}

/**
 * Fixed-capacity episodic ring buffer for working-memory recall.
 */
export class EpisodicRingBuffer {
  /**
   * @param {number} [capacity=32]
   * @param {number} [dim=32]
   */
  constructor(capacity = 32, dim = 32) {
    this.capacity = capacity;
    this.dim = dim;
    this.data = new Float32Array(capacity * dim);
    this.cursor = 0;
    this.count = 0;
  }

  clear() {
    this.data.fill(0);
    this.cursor = 0;
    this.count = 0;
  }

  /** @param {Float32Array} vec */
  write(vec) {
    const off = this.cursor * this.dim;
    const copyLen = Math.min(this.dim, vec.length);
    for (let i = 0; i < copyLen; i++) {
      this.data[off + i] = vec[i];
    }
    this.cursor = (this.cursor + 1) % this.capacity;
    this.count = Math.min(this.capacity, this.count + 1);
  }

  /**
   * Dot-product softmax recall over stored episodes.
   * @param {Float32Array} queryVec
   * @returns {Float32Array}
   */
  recall(queryVec) {
    const out = new Float32Array(this.dim);
    if (this.count === 0) return out;

    const scores = new Float32Array(this.count);
    let maxS = -Infinity;
    for (let idx = 0; idx < this.count; idx++) {
      const base = idx * this.dim;
      let dot = 0;
      for (let d = 0; d < this.dim; d++) {
        dot += (queryVec[d] || 0) * this.data[base + d];
      }
      scores[idx] = dot;
      if (dot > maxS) maxS = dot;
    }

    let sumExp = 0;
    for (let idx = 0; idx < this.count; idx++) {
      scores[idx] = Math.exp(scores[idx] - maxS);
      sumExp += scores[idx];
    }

    for (let idx = 0; idx < this.count; idx++) {
      const w = scores[idx] / (sumExp || 1);
      const base = idx * this.dim;
      for (let d = 0; d < this.dim; d++) {
        out[d] += w * this.data[base + d];
      }
    }
    return out;
  }
}

/**
 * Top-K routed 4-expert Off-Grid Cortex neural model with episodic memory.
 */
export class CortexModel {
  /**
   * @param {number} inputDim
   * @param {number} hiddenDim
   * @param {number} outputDim
   * @param {number} [numExperts=4]
   * @param {() => number} [rng=Math.random]
   */
  constructor(inputDim, hiddenDim, outputDim, numExperts = 4, rng = Math.random) {
    this.inputDim = inputDim;
    this.hiddenDim = hiddenDim;
    this.outputDim = outputDim;
    this.numExperts = numExperts;

    this.workingMemory = new Float32Array(hiddenDim);
    this.episodic = new EpisodicRingBuffer(32, hiddenDim);

    this.routerW = Tensor.randn([inputDim, numExperts], 0.2, false, rng);
    this.encW = Tensor.randn([inputDim, hiddenDim], 0.16, true, rng);
    this.experts = Array.from({ length: numExperts }, () =>
      Tensor.randn([hiddenDim, hiddenDim], 0.16, true, rng)
    );
    this.decW = Tensor.randn([hiddenDim, outputDim], 0.14, true, rng);

    this.fireCounts = new Array(numExperts).fill(0);
    this.lastSelected = [
      { index: 0, weight: 0.5 },
      { index: 1, weight: 0.5 }
    ];
  }

  /** @returns {Tensor[]} */
  allParams() {
    return [this.encW, ...this.experts, this.decW];
  }

  /**
   * Routes a batch summary vector to Top-K experts.
   * @param {Float32Array} meanInput
   * @param {number} topK
   * @returns {Array<{ index: number, weight: number }>}
   */
  routeTopK(meanInput, topK) {
    const k = Math.max(1, Math.min(this.numExperts, topK));
    const scored = [];
    for (let e = 0; e < this.numExperts; e++) {
      let s = 0;
      for (let i = 0; i < this.inputDim; i++) {
        s += meanInput[i] * this.routerW.data[i * this.numExperts + e];
      }
      scored.push({ index: e, score: s });
    }
    scored.sort((a, b) => b.score - a.score);
    const top = scored.slice(0, k);
    const maxScore = top[0].score;
    let expSum = 0;
    const exps = top.map((item) => {
      const val = Math.exp(item.score - maxScore);
      expSum += val;
      return val;
    });

    const selected = top.map((item, i) => ({
      index: item.index,
      weight: exps[i] / (expSum || 1)
    }));

    this.lastSelected = selected;
    for (const s of selected) {
      this.fireCounts[s.index] += 1;
    }
    return selected;
  }

  /**
   * Forward pass over a mini-batch of shape [batchSize, inputDim].
   * @param {AutogradTape} tape
   * @param {Float32Array} batchInput
   * @param {number} batchSize
   * @param {number} topK
   * @param {boolean} [updateMemory=true]
   */
  forwardBatch(tape, batchInput, batchSize, topK, updateMemory = true) {
    const inDim = this.inputDim;
    const hDim = this.hiddenDim;
    const outDim = this.outputDim;

    const meanIn = new Float32Array(inDim);
    for (let b = 0; b < batchSize; b++) {
      const off = b * inDim;
      for (let i = 0; i < inDim; i++) {
        meanIn[i] += batchInput[off + i];
      }
    }
    for (let i = 0; i < inDim; i++) meanIn[i] /= Math.max(1, batchSize);

    const selected = this.routeTopK(meanIn, topK);
    const recalled = this.episodic.recall(this.workingMemory);

    const mixed = new Float32Array(batchSize * inDim);
    for (let b = 0; b < batchSize; b++) {
      const off = b * inDim;
      for (let i = 0; i < inDim; i++) {
        const wm = i < hDim ? 0.2 * this.workingMemory[i] : 0;
        const ep = i < hDim ? 0.1 * recalled[i] : 0;
        mixed[off + i] = batchInput[off + i] + wm + ep;
      }
    }

    const xTensor = new Tensor(mixed, [batchSize, inDim], { requiresGrad: false });
    const h0 = reluTensor(tape, matmulTensor(tape, xTensor, batchSize, inDim, this.encW, hDim));

    const activeParams = new Set([this.encW, this.decW]);
    let expertSum = null;

    for (const item of selected) {
      const expW = this.experts[item.index];
      activeParams.add(expW);
      const rawE = matmulTensor(tape, h0, batchSize, hDim, expW, hDim);
      const actE = reluTensor(tape, rawE);
      const weightedE = scaleTensor(tape, actE, item.weight);
      expertSum = expertSum ? addTensor(tape, expertSum, weightedE) : weightedE;
    }

    const stateTensor = expertSum ? addTensor(tape, h0, expertSum) : h0;

    if (updateMemory) {
      for (let d = 0; d < hDim; d++) {
        let avg = 0;
        for (let b = 0; b < batchSize; b++) {
          avg += stateTensor.data[b * hDim + d];
        }
        avg /= Math.max(1, batchSize);
        this.workingMemory[d] = Math.max(-1.5, Math.min(1.5, 0.75 * this.workingMemory[d] + 0.25 * avg));
      }
      this.episodic.write(this.workingMemory);
    }

    const pred = matmulTensor(tape, stateTensor, batchSize, hDim, this.decW, outDim);
    return { pred, selected, activeParams };
  }

  /**
   * Serializes model parameters and memory state into a JSON-safe object.
   * @returns {object}
   */
  toCheckpoint() {
    return {
      format: 'offgrid-cortex-checkpoint-v1',
      architecture: {
        inputDim: this.inputDim,
        hiddenDim: this.hiddenDim,
        outputDim: this.outputDim,
        numExperts: this.numExperts
      },
      weights: {
        routerW: Array.from(this.routerW.data),
        encW: Array.from(this.encW.data),
        experts: this.experts.map((exp) => Array.from(exp.data)),
        decW: Array.from(this.decW.data)
      },
      memory: {
        workingMemory: Array.from(this.workingMemory),
        episodic: {
          capacity: this.episodic.capacity,
          dim: this.episodic.dim,
          cursor: this.episodic.cursor,
          count: this.episodic.count,
          data: Array.from(this.episodic.data)
        }
      },
      fireCounts: this.fireCounts.slice()
    };
  }

  /**
   * Restores a CortexModel from a serialized checkpoint object.
   * @param {any} ckpt
   * @returns {CortexModel}
   */
  static fromCheckpoint(ckpt) {
    const { inputDim, hiddenDim, outputDim, numExperts } = ckpt.architecture;
    const model = new CortexModel(inputDim, hiddenDim, outputDim, numExperts);
    model.routerW = new Tensor(Float32Array.from(ckpt.weights.routerW), [inputDim, numExperts], {
      requiresGrad: false
    });
    model.encW = new Tensor(Float32Array.from(ckpt.weights.encW), [inputDim, hiddenDim], {
      requiresGrad: true
    });
    model.experts = ckpt.weights.experts.map(
      (arr) => new Tensor(Float32Array.from(arr), [hiddenDim, hiddenDim], { requiresGrad: true })
    );
    model.decW = new Tensor(Float32Array.from(ckpt.weights.decW), [hiddenDim, outputDim], {
      requiresGrad: true
    });
    model.workingMemory = Float32Array.from(ckpt.memory.workingMemory);
    model.episodic.capacity = ckpt.memory.episodic.capacity;
    model.episodic.dim = ckpt.memory.episodic.dim;
    model.episodic.cursor = ckpt.memory.episodic.cursor;
    model.episodic.count = ckpt.memory.episodic.count;
    model.episodic.data = Float32Array.from(ckpt.memory.episodic.data);
    model.fireCounts = ckpt.fireCounts.slice();
    return model;
  }
}

/**
 * AdamW optimizer with optional sparse expert parameter filtering.
 */
export class AdamWOptimizer {
  /**
   * @param {Tensor[]} params
   * @param {number} [lr=0.012]
   * @param {number} [beta1=0.9]
   * @param {number} [beta2=0.999]
   * @param {number} [weightDecay=0.005]
   */
  constructor(params, lr = 0.012, beta1 = 0.9, beta2 = 0.999, weightDecay = 0.005) {
    this.params = params;
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.weightDecay = weightDecay;
    this.eps = 1e-8;
    this.t = 0;
    this.m = params.map((p) => new Float32Array(p.data.length));
    this.v = params.map((p) => new Float32Array(p.data.length));
  }

  zeroGrad() {
    for (const p of this.params) p.zeroGrad();
  }

  /** @param {Set<Tensor> | null} [activeSet=null] */
  step(activeSet = null) {
    this.t += 1;
    const bc1 = 1 - Math.pow(this.beta1, this.t);
    const bc2 = 1 - Math.pow(this.beta2, this.t);

    for (let idx = 0; idx < this.params.length; idx++) {
      const p = this.params[idx];
      if (!p.requiresGrad || !p.grad) continue;
      if (activeSet && !activeSet.has(p)) continue;

      const d = p.data;
      const g = p.grad;
      const m = this.m[idx];
      const v = this.v[idx];
      const lr = this.lr;
      const wd = this.weightDecay;

      for (let i = 0; i < d.length; i++) {
        const gi = g[i];
        m[i] = this.beta1 * m[i] + (1 - this.beta1) * gi;
        v[i] = this.beta2 * v[i] + (1 - this.beta2) * gi * gi;
        const mHat = m[i] / bc1;
        const vHat = v[i] / bc2;
        d[i] -= lr * (mHat / (Math.sqrt(vHat) + this.eps) + wd * d[i]);
      }
    }
  }
}

/**
 * Loads the headerless 608-column CSV into typed { input, target, regime } samples.
 * @param {string} csvPath
 * @param {number} [inputDim=32]
 * @param {number} [targetDim=576]
 * @returns {Array<{ input: Float32Array, target: Float32Array, regime: number }>}
 */
export function loadCortexVisualCsv(csvPath, inputDim = 32, targetDim = 576) {
  const raw = fs.readFileSync(csvPath, 'utf8');
  const lines = raw.split(/\r?\n/).filter((l) => l.length > 0);
  const expectedCols = inputDim + targetDim;

  return lines.map((line, idx) => {
    const parts = line.split(',');
    if (parts.length !== expectedCols) {
      throw new Error(`Row ${idx}: expected ${expectedCols} columns, got ${parts.length}`);
    }
    const input = new Float32Array(inputDim);
    for (let i = 0; i < inputDim; i++) input[i] = Number(parts[i]);
    const target = new Float32Array(targetDim);
    for (let p = 0; p < targetDim; p++) target[p] = Number(parts[inputDim + p]);

    let regime = 0;
    for (let k = 0; k < 4; k++) {
      if (input[k] === 1) {
        regime = k;
        break;
      }
    }
    return { input, target, regime };
  });
}
