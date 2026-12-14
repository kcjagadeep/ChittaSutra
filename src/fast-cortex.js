import { EpisodicRingBuffer } from './cortex-engine.js';
import {
  addBiasReluInto,
  biasBackwardInto,
  matmulBackwardInto,
  matmulInto,
  reluBiasBackwardInto
} from './fast-ops.js';

/**
 * Parameter container with contiguous Float32Array data and gradient buffers.
 */
export class Param {
  /**
   * @param {Float32Array} data
   * @param {number[]} shape
   * @param {boolean} [requiresGrad=true]
   */
  constructor(data, shape, requiresGrad = true) {
    this.data = data;
    this.shape = shape;
    this.requiresGrad = requiresGrad;
    this.grad = requiresGrad ? new Float32Array(data.length) : null;
  }

  /**
   * Creates a Gaussian-initialized parameter.
   * @param {number[]} shape
   * @param {number} std
   * @param {boolean} [requiresGrad=true]
   * @param {() => number} [rng=Math.random]
   * @returns {Param}
   */
  static randn(shape, std, requiresGrad = true, rng = Math.random) {
    const len = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(len);
    for (let i = 0; i < len; i += 2) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      const mag = std * Math.sqrt(-2.0 * Math.log(u1));
      data[i] = mag * Math.cos(2.0 * Math.PI * u2);
      if (i + 1 < len) {
        data[i + 1] = mag * Math.sin(2.0 * Math.PI * u2);
      }
    }
    return new Param(data, shape, requiresGrad);
  }

  /**
   * Creates a zero-initialized parameter.
   * @param {number[]} shape
   * @param {boolean} [requiresGrad=true]
   * @returns {Param}
   */
  static zeros(shape, requiresGrad = true) {
    const len = shape.reduce((a, b) => a * b, 1);
    return new Param(new Float32Array(len), shape, requiresGrad);
  }

  zeroGrad() {
    if (this.grad) this.grad.fill(0);
  }
}

/**
 * High-speed, zero-allocation Off-Grid Cortex MoE model for CPU training.
 * Supports Top-K routing, learnable biases, optional episodic memory, and checkpoint I/O.
 */
export class FastCortexModel {
  /**
   * @param {object} config
   * @param {number} config.inputDim
   * @param {number} config.hiddenDim
   * @param {number} config.outputDim
   * @param {number} [config.numExperts=4]
   * @param {number} [config.topK=2]
   * @param {boolean} [config.useMemory=true]
   * @param {boolean} [config.learnableRouter=true]
   * @param {() => number} [rng=Math.random]
   */
  constructor(config, rng = Math.random) {
    const {
      inputDim,
      hiddenDim,
      outputDim,
      numExperts = 4,
      topK = 2,
      useMemory = true,
      learnableRouter = true
    } = config;

    this.inputDim = inputDim;
    this.hiddenDim = hiddenDim;
    this.outputDim = outputDim;
    this.numExperts = numExperts;
    this.topK = Math.max(1, Math.min(numExperts, topK));
    this.useMemory = useMemory;
    this.learnableRouter = learnableRouter;

    this.workingMemory = new Float32Array(hiddenDim);
    this.episodic = new EpisodicRingBuffer(32, hiddenDim);

    // He initialization for ReLU encoder/experts; Xavier for output decoder
    const encStd = Math.sqrt(2 / Math.max(1, inputDim));
    const expStd = Math.sqrt(2 / Math.max(1, hiddenDim));
    const decStd = Math.sqrt(1 / Math.max(1, hiddenDim));

    this.routerW = Param.randn([inputDim, numExperts], 0.1, learnableRouter, rng);
    this.encW = Param.randn([inputDim, hiddenDim], encStd, true, rng);
    this.encB = Param.zeros([hiddenDim], true);
    this.experts = Array.from({ length: numExperts }, () => ({
      w: Param.randn([hiddenDim, hiddenDim], expStd, true, rng),
      b: Param.zeros([hiddenDim], true)
    }));
    this.decW = Param.randn([hiddenDim, outputDim], decStd, true, rng);
    this.decB = Param.zeros([outputDim], true);

    this.fireCounts = new Array(numExperts).fill(0);
    this.lastSelected = [];
    this._ws = null;
  }

  /** @returns {Param[]} */
  allParams() {
    const list = [this.encW, this.encB];
    for (const exp of this.experts) {
      list.push(exp.w, exp.b);
    }
    list.push(this.decW, this.decB);
    if (this.learnableRouter) list.push(this.routerW);
    return list;
  }

  /**
   * Pre-allocates or grows reusable typed-array scratch buffers for batchSize.
   * @param {number} batchSize
   */
  _ensureWorkspace(batchSize) {
    if (this._ws && this._ws.capacity >= batchSize) {
      return this._ws;
    }
    const b = batchSize;
    const h = this.hiddenDim;
    const d = this.inputDim;
    const o = this.outputDim;

    this._ws = {
      capacity: b,
      meanIn: new Float32Array(d),
      mixedIn: new Float32Array(b * d),
      h0: new Float32Array(b * h),
      h0Grad: new Float32Array(b * h),
      preGrad: new Float32Array(b * h),
      scaledGrad: new Float32Array(b * h),
      expertActs: Array.from({ length: this.numExperts }, () => new Float32Array(b * h)),
      state: new Float32Array(b * h),
      stateGrad: new Float32Array(b * h),
      pred: new Float32Array(b * o),
      predGrad: new Float32Array(b * o),
      routerScores: new Float32Array(this.numExperts),
      routerExps: new Float32Array(this.numExperts)
    };
    return this._ws;
  }

  /**
   * Routes a batch summary vector to Top-K experts with zero object churn.
   * @param {Float32Array} meanIn
   * @param {number} topK
   * @returns {Array<{ index: number, weight: number }>}
   */
  routeTopK(meanIn, topK) {
    const k = Math.max(1, Math.min(this.numExperts, topK));
    const scored = [];
    const rw = this.routerW.data;
    for (let e = 0; e < this.numExperts; e++) {
      let s = 0;
      for (let i = 0; i < this.inputDim; i++) {
        s += meanIn[i] * rw[i * this.numExperts + e];
      }
      scored.push({ index: e, score: s });
    }
    scored.sort((a, b) => b.score - a.score);
    const top = scored.slice(0, k);
    const maxScore = top[0].score;
    let expSum = 0;
    for (let i = 0; i < k; i++) {
      const val = Math.exp(top[i].score - maxScore);
      top[i].weight = val;
      expSum += val;
    }
    const inv = 1 / (expSum || 1);
    for (let i = 0; i < k; i++) {
      top[i].weight *= inv;
      this.fireCounts[top[i].index] += 1;
    }
    this.lastSelected = top;
    return top;
  }

  /**
   * Zero-allocation forward pass over a mini-batch [batchSize x inputDim].
   * @param {Float32Array} batchInput
   * @param {number} batchSize
   * @param {boolean} [updateMemory=true]
   * @param {number} [topK=this.topK]
   * @returns {{ pred: Float32Array, predGrad: Float32Array, selected: Array<{ index: number, weight: number }>, activeSet: Set<Param> }}
   */
  forward(batchInput, batchSize, updateMemory = true, topK = this.topK) {
    const ws = this._ensureWorkspace(batchSize);
    const inDim = this.inputDim;
    const hDim = this.hiddenDim;
    const outDim = this.outputDim;

    const meanIn = ws.meanIn;
    meanIn.fill(0);
    for (let b = 0; b < batchSize; b++) {
      const off = b * inDim;
      for (let i = 0; i < inDim; i++) {
        meanIn[i] += batchInput[off + i];
      }
    }
    const invB = 1 / Math.max(1, batchSize);
    for (let i = 0; i < inDim; i++) meanIn[i] *= invB;

    const selected = this.routeTopK(meanIn, topK);

    const mixed = ws.mixedIn;
    const mixedLen = batchSize * inDim;
    if (this.useMemory) {
      const recalled = this.episodic.recall(this.workingMemory);
      const memDims = Math.min(inDim, hDim);
      for (let b = 0; b < batchSize; b++) {
        const off = b * inDim;
        mixed.set(batchInput.subarray(off, off + inDim), off);
        for (let i = 0; i < memDims; i++) {
          mixed[off + i] += 0.2 * this.workingMemory[i] + 0.1 * recalled[i];
        }
      }
    } else {
      mixed.set(batchInput.subarray(0, mixedLen), 0);
    }

    // Encoder: h0 = relu(mixed @ encW + encB)
    const h0 = ws.h0;
    matmulInto(mixed, batchSize, inDim, this.encW.data, hDim, h0, false);
    addBiasReluInto(h0, this.encB.data, batchSize, hDim, h0, true);

    // State initialized to residual h0
    const state = ws.state;
    const stateLen = batchSize * hDim;
    state.set(h0.subarray(0, stateLen), 0);

    const activeSet = new Set([this.encW, this.encB, this.decW, this.decB]);
    if (this.learnableRouter) activeSet.add(this.routerW);

    for (let sIdx = 0; sIdx < selected.length; sIdx++) {
      const item = selected[sIdx];
      const exp = this.experts[item.index];
      activeSet.add(exp.w);
      activeSet.add(exp.b);

      const act = ws.expertActs[sIdx];
      matmulInto(h0, batchSize, hDim, exp.w.data, hDim, act, false);
      addBiasReluInto(act, exp.b.data, batchSize, hDim, act, true);

      const w = item.weight;
      for (let i = 0; i < stateLen; i++) {
        state[i] += w * act[i];
      }
    }

    if (updateMemory && this.useMemory) {
      for (let d = 0; d < hDim; d++) {
        let avg = 0;
        for (let b = 0; b < batchSize; b++) {
          avg += state[b * hDim + d];
        }
        avg *= invB;
        this.workingMemory[d] = Math.max(-1.5, Math.min(1.5, 0.75 * this.workingMemory[d] + 0.25 * avg));
      }
      this.episodic.write(this.workingMemory);
    }

    // Decoder: pred = state @ decW + decB
    const pred = ws.pred;
    matmulInto(state, batchSize, hDim, this.decW.data, outDim, pred, false);
    addBiasReluInto(pred, this.decB.data, batchSize, outDim, pred, false);

    return { pred, predGrad: ws.predGrad, selected, activeSet };
  }

  /**
   * Zeros gradients for all parameters (or only activeSet if provided).
   * @param {Set<Param> | null} [activeSet=null]
   */
  zeroGrad(activeSet = null) {
    if (activeSet) {
      for (const p of activeSet) p.zeroGrad();
    } else {
      for (const p of this.allParams()) p.zeroGrad();
    }
  }

  /**
   * Zero-allocation analytical backward pass given ws.predGrad [batchSize x outputDim].
   * @param {number} batchSize
   * @param {Array<{ index: number, weight: number }>} selected
   */
  backward(batchSize, selected) {
    const ws = this._ws;
    const inDim = this.inputDim;
    const hDim = this.hiddenDim;
    const outDim = this.outputDim;
    const stateLen = batchSize * hDim;

    // 1. Decoder backward
    biasBackwardInto(ws.predGrad, batchSize, outDim, this.decB.grad);
    matmulBackwardInto(
      ws.state,
      this.decW.data,
      ws.predGrad,
      batchSize,
      hDim,
      outDim,
      ws.stateGrad,
      this.decW.grad,
      false,
      true
    );

    // 2. Residual skip gradient: dL/dh0 starts with dL/dstate
    ws.h0Grad.set(ws.stateGrad.subarray(0, stateLen), 0);

    // 3. Active experts backward
    const weightGrads = this.learnableRouter ? new Float32Array(selected.length) : null;

    for (let sIdx = 0; sIdx < selected.length; sIdx++) {
      const item = selected[sIdx];
      const exp = this.experts[item.index];
      const act = ws.expertActs[sIdx];
      const w = item.weight;

      if (weightGrads) {
        let dot = 0;
        for (let i = 0; i < stateLen; i++) {
          dot += ws.stateGrad[i] * act[i];
        }
        weightGrads[sIdx] = dot;
      }

      for (let i = 0; i < stateLen; i++) {
        ws.scaledGrad[i] = w * ws.stateGrad[i];
      }

      reluBiasBackwardInto(act, ws.scaledGrad, batchSize, hDim, ws.preGrad, exp.b.grad);
      matmulBackwardInto(
        ws.h0,
        exp.w.data,
        ws.preGrad,
        batchSize,
        hDim,
        hDim,
        ws.h0Grad,
        exp.w.grad,
        true,
        true
      );
    }

    // 4. Optional differentiable Top-K softmax router backward
    if (this.learnableRouter && weightGrads && selected.length > 1) {
      let sumWg = 0;
      for (let i = 0; i < selected.length; i++) {
        sumWg += selected[i].weight * weightGrads[i];
      }
      const rwGrad = this.routerW.grad;
      const meanIn = ws.meanIn;
      for (let sIdx = 0; sIdx < selected.length; sIdx++) {
        const { index, weight } = selected[sIdx];
        const scoreGrad = weight * (weightGrads[sIdx] - sumWg);
        for (let i = 0; i < inDim; i++) {
          rwGrad[i * this.numExperts + index] += meanIn[i] * scoreGrad;
        }
      }
    }

    // 5. Encoder backward
    reluBiasBackwardInto(ws.h0, ws.h0Grad, batchSize, hDim, ws.preGrad, this.encB.grad);
    matmulBackwardInto(
      ws.mixedIn,
      this.encW.data,
      ws.preGrad,
      batchSize,
      inDim,
      hDim,
      null,
      this.encW.grad,
      false,
      true
    );
  }

  /**
   * Serializes model weights and memory state to a JSON-safe checkpoint.
   * @returns {object}
   */
  toCheckpoint() {
    return {
      format: 'offgrid-fast-cortex-v1',
      architecture: {
        inputDim: this.inputDim,
        hiddenDim: this.hiddenDim,
        outputDim: this.outputDim,
        numExperts: this.numExperts,
        topK: this.topK,
        useMemory: this.useMemory,
        learnableRouter: this.learnableRouter
      },
      weights: {
        routerW: Array.from(this.routerW.data),
        encW: Array.from(this.encW.data),
        encB: Array.from(this.encB.data),
        experts: this.experts.map((exp) => ({
          w: Array.from(exp.w.data),
          b: Array.from(exp.b.data)
        })),
        decW: Array.from(this.decW.data),
        decB: Array.from(this.decB.data)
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
   * Restores a FastCortexModel from a saved checkpoint object.
   * @param {any} ckpt
   * @returns {FastCortexModel}
   */
  static fromCheckpoint(ckpt) {
    const arch = ckpt.architecture;
    const model = new FastCortexModel(arch);
    model.routerW = new Param(
      Float32Array.from(ckpt.weights.routerW),
      [arch.inputDim, arch.numExperts],
      Boolean(arch.learnableRouter)
    );
    model.encW = new Param(
      Float32Array.from(ckpt.weights.encW),
      [arch.inputDim, arch.hiddenDim],
      true
    );
    model.encB = new Param(Float32Array.from(ckpt.weights.encB), [arch.hiddenDim], true);
    model.experts = ckpt.weights.experts.map((exp) => ({
      w: new Param(Float32Array.from(exp.w), [arch.hiddenDim, arch.hiddenDim], true),
      b: new Param(Float32Array.from(exp.b), [arch.hiddenDim], true)
    }));
    model.decW = new Param(
      Float32Array.from(ckpt.weights.decW),
      [arch.hiddenDim, arch.outputDim],
      true
    );
    model.decB = new Param(Float32Array.from(ckpt.weights.decB), [arch.outputDim], true);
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
 * AdamW optimizer with decoupled weight decay, sparse expert filtering, and dynamic LR.
 */
export class FastAdamW {
  /**
   * @param {Param[]} params
   * @param {{ lr?: number, beta1?: number, beta2?: number, weightDecay?: number }} [opts]
   */
  constructor(params, opts = {}) {
    this.params = params;
    this.paramIndex = new Map(params.map((p, idx) => [p, idx]));
    this.lr = opts.lr ?? 0.003;
    this.beta1 = opts.beta1 ?? 0.9;
    this.beta2 = opts.beta2 ?? 0.999;
    this.weightDecay = opts.weightDecay ?? 0.001;
    this.eps = 1e-8;
    this.t = 0;
    this.m = params.map((p) => new Float32Array(p.data.length));
    this.v = params.map((p) => new Float32Array(p.data.length));
  }

  /**
   * Executes one AdamW update step.
   * @param {Set<Param> | null} [activeSet=null]
   * @param {number} [lr=this.lr]
   */
  step(activeSet = null, lr = this.lr) {
    this.t += 1;
    const b1 = this.beta1;
    const b2 = this.beta2;
    const oneMinusB1 = 1 - b1;
    const oneMinusB2 = 1 - b2;
    const invBc1 = 1 / (1 - Math.pow(b1, this.t));
    const invBc2 = 1 / (1 - Math.pow(b2, this.t));
    const wd = this.weightDecay;
    const eps = this.eps;

    const iterList = activeSet ? activeSet : this.params;
    for (const p of iterList) {
      if (!p.requiresGrad || !p.grad) continue;
      const idx = this.paramIndex.get(p);
      if (idx === undefined) continue;

      const d = p.data;
      const g = p.grad;
      const m = this.m[idx];
      const v = this.v[idx];
      const len = d.length;
      const applyWd = p.shape.length > 1 ? wd : 0; // Do not decay 1D bias vectors

      for (let i = 0; i < len; i++) {
        const gi = g[i];
        const mi = b1 * m[i] + oneMinusB1 * gi;
        const vi = b2 * v[i] + oneMinusB2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi * invBc1;
        const vHat = vi * invBc2;
        d[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + applyWd * d[i]);
      }
    }
  }
}
