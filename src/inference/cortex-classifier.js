/**
 * ChittaSutra inference — run a trained FastCortexModel anywhere (zero dependencies).
 *
 * A small, dependency-free forward pass for exported models. It uses no Node
 * APIs, so the same file runs in browsers, Web Workers, Deno, Bun and Node.
 *
 *   import { CortexClassifier } from './cortex-classifier.js';
 *   const clf = CortexClassifier.fromSafetensors(bytes);   // Uint8Array or ArrayBuffer
 *   const out = clf.predict(pixels);                       // Float32Array [inputDim], values 0..1
 *   out.label;      // 7
 *   out.probs;      // Float32Array [numClasses], softmax
 *   out.experts;    // [{ index: 3, weight: 0.71 }, { index: 0, weight: 0.29 }]
 *   clf.setTopK(4);  // use 4 experts per input instead of the trained value
 *
 * The computation matches FastCortexModel.forward() with batch size 1 and memory off.
 */

import { decodeSafetensors } from '../io/safetensors.js';

export class CortexClassifier {
  /**
   * @param {object} arch - { inputDim, hiddenDim, outputDim, numExperts, topK }
   * @param {Record<string, Float32Array>} w - named weight arrays (see tensor names below)
   * @param {Record<string, string>} [metadata]
   */
  constructor(arch, w, metadata = {}) {
    this.arch = arch;
    this.metadata = metadata;
    this.inputDim = arch.inputDim;
    this.hiddenDim = arch.hiddenDim;
    this.outputDim = arch.outputDim;
    this.numExperts = arch.numExperts;
    this.topK = arch.topK;
    this.routerW = w['router.weight'];
    this.encW = w['encoder.weight'];
    this.encB = w['encoder.bias'];
    this.expW = Array.from({ length: arch.numExperts }, (_, e) => w[`experts.${e}.weight`]);
    this.expB = Array.from({ length: arch.numExperts }, (_, e) => w[`experts.${e}.bias`]);
    this.decW = w['decoder.weight'];
    this.decB = w['decoder.bias'];
    // Scratch buffers, allocated once
    this.h0 = new Float32Array(arch.hiddenDim);
    this.act = new Float32Array(arch.hiddenDim);
    this.state = new Float32Array(arch.hiddenDim);
    this.scores = new Float32Array(arch.numExperts);
  }

  /** @param {Uint8Array | ArrayBuffer} bytes - a .safetensors file exported by ChittaSutra */
  static fromSafetensors(bytes) {
    const { tensors, metadata } = decodeSafetensors(bytes);
    if (!metadata.architecture) throw new Error('Not a ChittaSutra model: missing "architecture" metadata');
    const arch = JSON.parse(metadata.architecture);
    const w = Object.fromEntries(Object.entries(tensors).map(([k, t]) => [k, t.data]));
    return new CortexClassifier(arch, w, metadata);
  }

  /**
   * Changes how many experts are used per input (1..numExperts) without retraining.
   * Accuracy may change, since the model was trained with arch.topK.
   * @param {number} k
   */
  setTopK(k) {
    const v = Math.round(Number(k));
    if (!(v >= 1 && v <= this.numExperts)) throw new RangeError(`topK must be between 1 and ${this.numExperts}`);
    this.topK = v;
    return this;
  }

  /**
   * Parameters actually used to classify one input at a given Top-K.
   * @param {number} [k=this.topK]
   */
  activeParams(k = this.topK) {
    const { inputDim: d, hiddenDim: h, outputDim: o, numExperts: e } = this.arch;
    return d * e + d * h + h + k * (h * h + h) + h * o + o;
  }

  /** Total parameter count. */
  get numParams() {
    const { inputDim: d, hiddenDim: h, outputDim: o, numExperts: e } = this.arch;
    return d * e + d * h + h + e * (h * h + h) + h * o + o;
  }

  /**
   * @param {Float32Array | number[]} x - [inputDim], already scaled (pixels / 255)
   * @returns {{ label: number, probs: Float32Array, logits: Float32Array, experts: {index:number, weight:number}[] }}
   */
  predict(x) {
    const d = this.inputDim;
    const h = this.hiddenDim;
    const o = this.outputDim;
    const E = this.numExperts;

    // 1. Router: score every expert, keep Top-K, softmax over their scores
    const scores = this.scores;
    scores.fill(0);
    for (let i = 0; i < d; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const row = i * E;
      for (let e = 0; e < E; e++) scores[e] += xi * this.routerW[row + e];
    }
    const order = Array.from({ length: E }, (_, e) => e).sort((a, b) => scores[b] - scores[a]);
    const top = order.slice(0, this.topK);
    const maxS = scores[top[0]];
    let sum = 0;
    const experts = top.map((index) => {
      const weight = Math.exp(scores[index] - maxS);
      sum += weight;
      return { index, weight };
    });
    for (const ex of experts) ex.weight /= sum;

    // 2. Encoder: h0 = relu(x · encW + encB)
    const h0 = this.h0;
    h0.set(this.encB);
    for (let i = 0; i < d; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const row = i * h;
      for (let j = 0; j < h; j++) h0[j] += xi * this.encW[row + j];
    }
    for (let j = 0; j < h; j++) if (h0[j] < 0) h0[j] = 0;

    // 3. Residual mixture of the chosen experts
    const state = this.state;
    state.set(h0);
    const act = this.act;
    for (const { index, weight } of experts) {
      const W = this.expW[index];
      act.set(this.expB[index]);
      for (let i = 0; i < h; i++) {
        const hi = h0[i];
        if (hi === 0) continue;
        const row = i * h;
        for (let j = 0; j < h; j++) act[j] += hi * W[row + j];
      }
      for (let j = 0; j < h; j++) if (act[j] > 0) state[j] += weight * act[j];
    }

    // 4. Decoder → logits → softmax
    const logits = new Float32Array(o);
    logits.set(this.decB);
    for (let i = 0; i < h; i++) {
      const si = state[i];
      if (si === 0) continue;
      const row = i * o;
      for (let k = 0; k < o; k++) logits[k] += si * this.decW[row + k];
    }
    let label = 0;
    for (let k = 1; k < o; k++) if (logits[k] > logits[label]) label = k;
    const probs = new Float32Array(o);
    let z = 0;
    for (let k = 0; k < o; k++) z += probs[k] = Math.exp(logits[k] - logits[label]);
    for (let k = 0; k < o; k++) probs[k] /= z;

    return { label, probs, logits, experts };
  }
}

/**
 * Converts a FastCortexModel checkpoint (from model.toCheckpoint() / checkpoint.json)
 * into named tensors ready for encodeSafetensors().
 * @param {object} ckpt
 */
export function checkpointToTensors(ckpt) {
  const a = ckpt.architecture;
  const f = (arr) => Float32Array.from(arr);
  const tensors = {
    'router.weight': { data: f(ckpt.weights.routerW), shape: [a.inputDim, a.numExperts] },
    'encoder.weight': { data: f(ckpt.weights.encW), shape: [a.inputDim, a.hiddenDim] },
    'encoder.bias': { data: f(ckpt.weights.encB), shape: [a.hiddenDim] },
    'decoder.weight': { data: f(ckpt.weights.decW), shape: [a.hiddenDim, a.outputDim] },
    'decoder.bias': { data: f(ckpt.weights.decB), shape: [a.outputDim] }
  };
  ckpt.weights.experts.forEach((ex, e) => {
    tensors[`experts.${e}.weight`] = { data: f(ex.w), shape: [a.hiddenDim, a.hiddenDim] };
    tensors[`experts.${e}.bias`] = { data: f(ex.b), shape: [a.hiddenDim] };
  });
  return tensors;
}
