import fs from 'node:fs';
import path from 'node:path';

const MAGIC = 'OGCD';
const HEADER_BYTES = 32;

/**
 * Deterministic Mulberry32 PRNG returning floats in [0, 1).
 * @param {number} seed
 * @returns {() => number}
 */
export function createPrng(seed = 20261215) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Contiguous typed-array dataset supporting zero-allocation mini-batch sampling.
 */
export class CortexDataset {
  /**
   * @param {object} opts
   * @param {Float32Array | Uint8Array} opts.inputs - Flat [count * inputDim]
   * @param {Float32Array | Uint8Array} opts.targets - Flat [count * targetDim]
   * @param {number} opts.count
   * @param {number} opts.inputDim
   * @param {number} opts.targetDim
   * @param {'classification' | 'regression'} [opts.task='regression']
   * @param {number} [opts.inputScale] - Multiplier applied when inputs is Uint8Array (default 1/255)
   * @param {number} [opts.targetScale] - Multiplier applied when targets is Uint8Array (default 1 for classification, 1/255 for regression)
   */
  constructor(opts) {
    this.inputs = opts.inputs;
    this.targets = opts.targets;
    this.count = opts.count;
    this.inputDim = opts.inputDim;
    this.targetDim = opts.targetDim;
    this.task = opts.task ?? 'regression';
    this.inputIsU8 = opts.inputs instanceof Uint8Array;
    this.targetIsU8 = opts.targets instanceof Uint8Array;
    this.inputScale = opts.inputScale ?? (this.inputIsU8 ? 1 / 255 : 1);
    this.targetScale =
      opts.targetScale ?? (this.targetIsU8 ? (this.task === 'classification' ? 1 : 1 / 255) : 1);
  }

  /**
   * Copies a mini-batch of samples into pre-allocated Float32Array buffers.
   * @param {Int32Array} indices
   * @param {number} startOffset
   * @param {number} batchSize
   * @param {Float32Array} xOut
   * @param {Float32Array | Uint8Array} yOut
   */
  fillBatch(indices, startOffset, batchSize, xOut, yOut) {
    const inDim = this.inputDim;
    const tDim = this.targetDim;
    const inp = this.inputs;
    const tgt = this.targets;
    const inScale = this.inputScale;
    const tScale = this.targetScale;

    for (let b = 0; b < batchSize; b++) {
      const idx = indices[startOffset + b];
      const srcIn = idx * inDim;
      const dstIn = b * inDim;
      if (this.inputIsU8) {
        for (let i = 0; i < inDim; i++) {
          xOut[dstIn + i] = inp[srcIn + i] * inScale;
        }
      } else {
        xOut.set(inp.subarray(srcIn, srcIn + inDim), dstIn);
      }

      const srcTgt = idx * tDim;
      const dstTgt = b * tDim;
      if (this.targetIsU8 && tScale === 1) {
        for (let j = 0; j < tDim; j++) {
          yOut[dstTgt + j] = tgt[srcTgt + j];
        }
      } else if (this.targetIsU8) {
        for (let j = 0; j < tDim; j++) {
          yOut[dstTgt + j] = tgt[srcTgt + j] * tScale;
        }
      } else {
        yOut.set(tgt.subarray(srcTgt, srcTgt + tDim), dstTgt);
      }
    }
  }

  /**
   * Splits this dataset into train and validation subsets.
   * @param {number} [trainFraction=0.9]
   * @param {number | null} [shuffleSeed=null]
   * @returns {{ train: CortexDataset, val: CortexDataset }}
   */
  split(trainFraction = 0.9, shuffleSeed = null) {
    const indices = new Int32Array(this.count);
    for (let i = 0; i < this.count; i++) indices[i] = i;
    if (shuffleSeed !== null) {
      const rng = createPrng(shuffleSeed);
      for (let i = this.count - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }
    }

    const trainCount = Math.max(1, Math.min(this.count - 1, Math.floor(this.count * trainFraction)));
    const valCount = this.count - trainCount;

    const makeSubset = (sliceStart, sliceLen) => {
      const InCtor = this.inputIsU8 ? Uint8Array : Float32Array;
      const TgtCtor = this.targetIsU8 ? Uint8Array : Float32Array;
      const inputs = new InCtor(sliceLen * this.inputDim);
      const targets = new TgtCtor(sliceLen * this.targetDim);

      for (let i = 0; i < sliceLen; i++) {
        const srcIdx = indices[sliceStart + i];
        inputs.set(
          this.inputs.subarray(srcIdx * this.inputDim, (srcIdx + 1) * this.inputDim),
          i * this.inputDim
        );
        targets.set(
          this.targets.subarray(srcIdx * this.targetDim, (srcIdx + 1) * this.targetDim),
          i * this.targetDim
        );
      }

      return new CortexDataset({
        inputs,
        targets,
        count: sliceLen,
        inputDim: this.inputDim,
        targetDim: this.targetDim,
        task: this.task,
        inputScale: this.inputScale,
        targetScale: this.targetScale
      });
    };

    return {
      train: makeSubset(0, trainCount),
      val: makeSubset(trainCount, valCount)
    };
  }
}

/**
 * Loads a headerless numeric CSV file directly into contiguous Float32Arrays.
 * @param {string} csvPath
 * @param {number} inputDim
 * @param {number} targetDim
 * @param {'classification' | 'regression'} [task='regression']
 * @returns {CortexDataset}
 */
export function loadCsvDataset(csvPath, inputDim, targetDim, task = 'regression') {
  const raw = fs.readFileSync(csvPath, 'utf8');
  const lines = raw.split(/\r?\n/).filter((l) => l.length > 0 && !l.startsWith('#'));
  const count = lines.length;
  const expectedCols = inputDim + targetDim;

  const inputs = new Float32Array(count * inputDim);
  const targets = new Float32Array(count * targetDim);

  for (let r = 0; r < count; r++) {
    const parts = lines[r].split(',');
    if (parts.length !== expectedCols) {
      throw new Error(`Row ${r}: expected ${expectedCols} columns, got ${parts.length}`);
    }
    const inOff = r * inputDim;
    for (let i = 0; i < inputDim; i++) inputs[inOff + i] = Number(parts[i]);
    const tOff = r * targetDim;
    for (let j = 0; j < targetDim; j++) targets[tOff + j] = Number(parts[inputDim + j]);
  }

  return new CortexDataset({ inputs, targets, count, inputDim, targetDim, task });
}

/**
 * Serializes a CortexDataset to a compact binary `.ogcd` file for instant loading.
 * @param {string} filePath
 * @param {CortexDataset} dataset
 */
export function saveBinaryDataset(filePath, dataset) {
  const header = Buffer.alloc(HEADER_BYTES);
  header.write(MAGIC, 0, 4, 'ascii');
  header.writeUInt32LE(1, 4); // version
  header.writeUInt32LE(dataset.count, 8);
  header.writeUInt32LE(dataset.inputDim, 12);
  header.writeUInt32LE(dataset.targetDim, 16);
  header.writeUInt32LE(dataset.inputIsU8 ? 1 : 0, 20);
  header.writeUInt32LE(dataset.targetIsU8 ? 1 : 0, 24);
  header.writeUInt32LE(dataset.task === 'classification' ? 1 : 0, 28);

  const inBuf = Buffer.from(
    dataset.inputs.buffer,
    dataset.inputs.byteOffset,
    dataset.inputs.byteLength
  );
  const tgtBuf = Buffer.from(
    dataset.targets.buffer,
    dataset.targets.byteOffset,
    dataset.targets.byteLength
  );

  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, Buffer.concat([header, inBuf, tgtBuf]));
}

/**
 * Loads a binary `.ogcd` dataset file into contiguous typed arrays in milliseconds.
 * @param {string} filePath
 * @returns {CortexDataset}
 */
export function loadBinaryDataset(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.byteLength < HEADER_BYTES || buf.toString('ascii', 0, 4) !== MAGIC) {
    throw new Error(`Invalid OGCD binary dataset file: ${filePath}`);
  }
  const version = buf.readUInt32LE(4);
  if (version !== 1) throw new Error(`Unsupported OGCD version: ${version}`);

  const count = buf.readUInt32LE(8);
  const inputDim = buf.readUInt32LE(12);
  const targetDim = buf.readUInt32LE(16);
  const inputIsU8 = buf.readUInt32LE(20) === 1;
  const targetIsU8 = buf.readUInt32LE(24) === 1;
  const task = buf.readUInt32LE(28) === 1 ? 'classification' : 'regression';

  const inBytes = count * inputDim * (inputIsU8 ? 1 : 4);
  const tgtBytes = count * targetDim * (targetIsU8 ? 1 : 4);

  const inSlice = buf.subarray(HEADER_BYTES, HEADER_BYTES + inBytes);
  const tgtSlice = buf.subarray(HEADER_BYTES + inBytes, HEADER_BYTES + inBytes + tgtBytes);

  // Copy into aligned typed arrays
  const inputs = inputIsU8
    ? new Uint8Array(inSlice)
    : new Float32Array(
        inSlice.buffer.slice(inSlice.byteOffset, inSlice.byteOffset + inSlice.byteLength)
      );
  const targets = targetIsU8
    ? new Uint8Array(tgtSlice)
    : new Float32Array(
        tgtSlice.buffer.slice(tgtSlice.byteOffset, tgtSlice.byteOffset + tgtSlice.byteLength)
      );

  return new CortexDataset({ inputs, targets, count, inputDim, targetDim, task });
}
