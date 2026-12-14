/**
 * Zero-allocation, cache-friendly Float32Array linear algebra and loss kernels
 * designed for fast multi-epoch CPU training in Node.js and browsers.
 */

/**
 * Row-major matrix multiply: C = A[m x k] @ B[k x n] (optionally accumulating).
 * Uses i-p-j loop order with zero-skipping for sparse/ReLU activations.
 * @param {Float32Array} a
 * @param {number} m
 * @param {number} k
 * @param {Float32Array} b
 * @param {number} n
 * @param {Float32Array} out
 * @param {boolean} [accumulate=false]
 */
export function matmulInto(a, m, k, b, n, out, accumulate = false) {
  const outLen = m * n;
  if (!accumulate) {
    out.fill(0, 0, outLen);
  }
  for (let i = 0; i < m; i++) {
    const aOff = i * k;
    const oOff = i * n;
    for (let p = 0; p < k; p++) {
      const av = a[aOff + p];
      if (av === 0) continue;
      const bOff = p * n;
      for (let j = 0; j < n; j++) {
        out[oOff + j] += av * b[bOff + j];
      }
    }
  }
}

/**
 * Backward pass for C = A[m x k] @ B[k x n].
 * Both aGrad and bGrad use stride-1 inner loops for L1 cache efficiency.
 * @param {Float32Array} a
 * @param {Float32Array} b
 * @param {Float32Array} outGrad
 * @param {number} m
 * @param {number} k
 * @param {number} n
 * @param {Float32Array | null} aGrad
 * @param {Float32Array | null} bGrad
 * @param {boolean} [accumulateA=true]
 * @param {boolean} [accumulateB=true]
 */
export function matmulBackwardInto(
  a,
  b,
  outGrad,
  m,
  k,
  n,
  aGrad,
  bGrad,
  accumulateA = true,
  accumulateB = true
) {
  if (aGrad) {
    if (!accumulateA) aGrad.fill(0, 0, m * k);
    for (let i = 0; i < m; i++) {
      const aOff = i * k;
      const oOff = i * n;
      for (let p = 0; p < k; p++) {
        const bOff = p * n;
        let sum = 0;
        for (let j = 0; j < n; j++) {
          sum += outGrad[oOff + j] * b[bOff + j];
        }
        aGrad[aOff + p] += sum;
      }
    }
  }

  if (bGrad) {
    if (!accumulateB) bGrad.fill(0, 0, k * n);
    for (let i = 0; i < m; i++) {
      const aOff = i * k;
      const oOff = i * n;
      for (let p = 0; p < k; p++) {
        const av = a[aOff + p];
        if (av === 0) continue;
        const bOff = p * n;
        for (let j = 0; j < n; j++) {
          bGrad[bOff + j] += av * outGrad[oOff + j];
        }
      }
    }
  }
}

/**
 * Adds bias [n] to each row of X [m x n] in-place or into out, optionally applying ReLU.
 * @param {Float32Array} x
 * @param {Float32Array | null} bias
 * @param {number} m
 * @param {number} n
 * @param {Float32Array} out
 * @param {boolean} [applyRelu=false]
 */
export function addBiasReluInto(x, bias, m, n, out, applyRelu = false) {
  for (let i = 0; i < m; i++) {
    const off = i * n;
    if (bias) {
      if (applyRelu) {
        for (let j = 0; j < n; j++) {
          const v = x[off + j] + bias[j];
          out[off + j] = v > 0 ? v : 0;
        }
      } else {
        for (let j = 0; j < n; j++) {
          out[off + j] = x[off + j] + bias[j];
        }
      }
    } else if (applyRelu) {
      for (let j = 0; j < n; j++) {
        const v = x[off + j];
        out[off + j] = v > 0 ? v : 0;
      }
    } else if (out !== x) {
      out.set(x.subarray(off, off + n), off);
    }
  }
}

/**
 * Backward pass through ReLU + bias addition.
 * Masks outGrad where post-ReLU `act <= 0` into `preGrad`, and accumulates into `biasGrad`.
 * @param {Float32Array} act - Post-ReLU activations [m x n]
 * @param {Float32Array} outGrad - Upstream gradient [m x n]
 * @param {number} m
 * @param {number} n
 * @param {Float32Array} preGrad - Output pre-activation gradient [m x n]
 * @param {Float32Array | null} biasGrad - Optional bias gradient [n]
 */
export function reluBiasBackwardInto(act, outGrad, m, n, preGrad, biasGrad) {
  for (let i = 0; i < m; i++) {
    const off = i * n;
    for (let j = 0; j < n; j++) {
      const g = act[off + j] > 0 ? outGrad[off + j] : 0;
      preGrad[off + j] = g;
      if (biasGrad) biasGrad[j] += g;
    }
  }
}

/**
 * Accumulates bias gradient from an unmasked linear output gradient [m x n].
 * @param {Float32Array} outGrad
 * @param {number} m
 * @param {number} n
 * @param {Float32Array} biasGrad
 */
export function biasBackwardInto(outGrad, m, n, biasGrad) {
  for (let i = 0; i < m; i++) {
    const off = i * n;
    for (let j = 0; j < n; j++) {
      biasGrad[j] += outGrad[off + j];
    }
  }
}

/**
 * Fused numerically-stable Softmax + Cross-Entropy loss and gradient.
 * @param {Float32Array} logits - [batchSize x numClasses]
 * @param {Uint8Array | Int32Array | Float32Array} labels - Class indices [batchSize]
 * @param {number} batchSize
 * @param {number} numClasses
 * @param {Float32Array | null} logitsGrad - Written with dL/dLogits if provided
 * @returns {{ loss: number, accuracy: number }}
 */
export function softmaxCrossEntropyInto(logits, labels, batchSize, numClasses, logitsGrad = null) {
  let lossSum = 0;
  let correct = 0;
  const invB = 1 / Math.max(1, batchSize);

  for (let b = 0; b < batchSize; b++) {
    const off = b * numClasses;
    const label = labels[b] | 0;

    let maxVal = -Infinity;
    let maxIdx = 0;
    for (let c = 0; c < numClasses; c++) {
      const v = logits[off + c];
      if (v > maxVal) {
        maxVal = v;
        maxIdx = c;
      }
    }
    if (maxIdx === label) correct += 1;

    let sumExp = 0;
    for (let c = 0; c < numClasses; c++) {
      const e = Math.exp(logits[off + c] - maxVal);
      if (logitsGrad) logitsGrad[off + c] = e;
      sumExp += e;
    }

    const invSum = 1 / (sumExp || 1);
    const probTarget = Math.exp(logits[off + label] - maxVal) * invSum;
    lossSum += -Math.log(Math.max(1e-12, probTarget));

    if (logitsGrad) {
      for (let c = 0; c < numClasses; c++) {
        const p = logitsGrad[off + c] * invSum;
        logitsGrad[off + c] = (c === label ? p - 1 : p) * invB;
      }
    }
  }

  return {
    loss: lossSum * invB,
    accuracy: correct * invB
  };
}

/**
 * Mean squared error loss + gradient written directly into predGrad.
 * @param {Float32Array} pred
 * @param {Float32Array} target
 * @param {number} len
 * @param {Float32Array | null} predGrad
 * @returns {number}
 */
export function mseLossInto(pred, target, len, predGrad = null) {
  let sqSum = 0;
  const invLen = 1 / Math.max(1, len);
  const gScale = 2 * invLen;

  if (predGrad) {
    for (let i = 0; i < len; i++) {
      const diff = pred[i] - target[i];
      sqSum += diff * diff;
      predGrad[i] = gScale * diff;
    }
  } else {
    for (let i = 0; i < len; i++) {
      const diff = pred[i] - target[i];
      sqSum += diff * diff;
    }
  }
  return sqSum * invLen;
}

/**
 * Clips global L2 norm of gradients across active parameter tensors in-place.
 * @param {Array<{ grad: Float32Array | null }>} params
 * @param {number} maxNorm
 * @returns {number} Pre-clip L2 norm
 */
export function clipGradNorm(params, maxNorm) {
  if (!(maxNorm > 0)) return 0;
  let sqNorm = 0;
  for (let p = 0; p < params.length; p++) {
    const g = params[p].grad;
    if (!g) continue;
    for (let i = 0; i < g.length; i++) {
      const gi = g[i];
      sqNorm += gi * gi;
    }
  }
  const norm = Math.sqrt(sqNorm);
  if (norm > maxNorm) {
    const scale = maxNorm / (norm + 1e-12);
    for (let p = 0; p < params.length; p++) {
      const g = params[p].grad;
      if (!g) continue;
      for (let i = 0; i < g.length; i++) {
        g[i] *= scale;
      }
    }
  }
  return norm;
}
