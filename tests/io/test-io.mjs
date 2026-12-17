/**
 * Tests for ChittaSutra's zero-dependency I/O modules.
 *   npm run test:io
 *
 * Self-contained: builds Snappy / Thrift / RLE / PNG inputs by hand. If the
 * MNIST Parquet files from Test 02 are present, they are checked as well.
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import {
  ThriftCompactReader,
  snappyUncompress,
  decodeRleBitPackedHybrid,
  decodePng,
  toGrayscale,
  resizeImage,
  ParquetFile,
  imageDatasetFromParquet,
  saveBinaryDataset,
  loadBinaryDataset,
  encodeSafetensors,
  decodeSafetensors,
  CortexClassifier,
  checkpointToTensors,
  mnistNormalize,
  FastCortexModel,
  createPrng
} from '../../src/index.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
let passed = 0;
let skipped = 0;

function test(name, fn) {
  try {
    const result = fn();
    if (result === 'skip') {
      skipped++;
      console.log(`[SKIP] ${name}`);
    } else {
      passed++;
      console.log(`[PASS] ${name}`);
    }
  } catch (err) {
    console.error(`[FAIL] ${name}\n       ${err.stack}`);
    process.exitCode = 1;
  }
}

const bytes = (...xs) => new Uint8Array(xs.flat());
const ascii = (s) => [...s].map((c) => c.charCodeAt(0));
const text = (u8) => String.fromCharCode(...u8);

// ---------------------------------------------------------------- Snappy
test('snappy: literal + overlapping 1-byte-offset copy', () => {
  // "aaaaaaaaaa" = literal "a" + copy(len 9, offset 1)
  const out = snappyUncompress(bytes(10, 0x00, ascii('a'), ((9 - 4) << 2) | 1, 0x01));
  assert.equal(text(out), 'aaaaaaaaaa');
});

test('snappy: 2-byte-offset copy', () => {
  // "abcdabcdabcd" = literal "abcd" + copy(len 8, offset 4)
  const out = snappyUncompress(bytes(12, (3 << 2) | 0, ascii('abcd'), ((8 - 1) << 2) | 2, 4, 0));
  assert.equal(text(out), 'abcdabcdabcd');
});

test('snappy: long literal (length in extra byte)', () => {
  const payload = Array.from({ length: 100 }, (_, i) => (i * 7) & 0xff);
  const out = snappyUncompress(bytes(100, 60 << 2, 99, payload));
  assert.deepEqual([...out], payload);
});

test('snappy: rejects corrupt offsets', () => {
  assert.throws(() => snappyUncompress(bytes(5, ((4 - 4) << 2) | 1, 0x01)), /offset/);
});

// ---------------------------------------------------------------- Thrift
test('thrift compact: struct with i32, binary, list, long-form id, i64 BigInt', () => {
  const big = 2n ** 60n;
  const zz = big << 1n; // zigzag of a positive number
  const varint = [];
  for (let v = zz; ; ) {
    const b = Number(v & 0x7fn);
    v >>= 7n;
    if (v === 0n) { varint.push(b); break; }
    varint.push(b | 0x80);
  }
  const buf = bytes(
    0x15, 10,                    // field 1: i32 5
    0x18, 2, ascii('hi'),        // field 2: binary "hi"
    0x29, 0x35, 2, 4, 6,         // field 4: list<i32> [1, 2, 3]
    0x01, 40,                    // field 20 (long form): bool true
    0x16, varint,                // field 21: i64 2^60
    0x00
  );
  const s = new ThriftCompactReader(buf).readStruct();
  assert.equal(s[1], 5);
  assert.equal(text(s[2]), 'hi');
  assert.deepEqual(s[4], [1, 2, 3]);
  assert.equal(s[20], true);
  assert.equal(s[21], big);
});

// ---------------------------------------------------------------- RLE / bit-packing hybrid
test('rle hybrid: RLE run', () => {
  assert.deepEqual([...decodeRleBitPackedHybrid(bytes(5 << 1, 3), 0, 2, 2, 5)], [3, 3, 3, 3, 3]);
});

test('rle hybrid: bit-packed run (spec example 0..7 at 3 bits)', () => {
  const out = decodeRleBitPackedHybrid(bytes(0x03, 0x88, 0xc6, 0xfa), 0, 4, 3, 8);
  assert.deepEqual([...out], [0, 1, 2, 3, 4, 5, 6, 7]);
});

// ---------------------------------------------------------------- PNG (tiny encoder for test inputs)
const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(u8) {
  let c = 0xffffffff;
  for (const b of u8) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  Buffer.from(data).copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}
/** Encodes packed rows, cycling filter types 0..4 so every unfilter path runs. */
function encodePng({ width, height, colorType, bitDepth, rows, bpp, palette, trns }) {
  const stride = rows[0].length;
  const raw = [];
  for (let y = 0; y < height; y++) {
    const f = y % 5;
    const cur = rows[y];
    const prev = y > 0 ? rows[y - 1] : new Uint8Array(stride);
    raw.push(f);
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? cur[x - bpp] : 0;
      const b = prev[x];
      const c = x >= bpp ? prev[x - bpp] : 0;
      const pred = [0, a, b, (a + b) >> 1, (() => {
        const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
        return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      })()][f];
      raw.push((cur[x] - pred) & 0xff);
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = bitDepth;
  ihdr[9] = colorType;
  const parts = [Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr)];
  if (palette) parts.push(chunk('PLTE', palette));
  if (trns) parts.push(chunk('tRNS', trns));
  parts.push(chunk('IDAT', zlib.deflateSync(Buffer.from(raw))), chunk('IEND', new Uint8Array(0)));
  return new Uint8Array(Buffer.concat(parts));
}
function randomRows(height, stride, seed) {
  let s = seed;
  return Array.from({ length: height }, () =>
    Uint8Array.from({ length: stride }, () => (s = (s * 1103515245 + 12345) >>> 0) >>> 24)
  );
}

for (const [colorType, ch, name] of [[0, 1, 'gray'], [2, 3, 'RGB'], [4, 2, 'gray+alpha'], [6, 4, 'RGBA']]) {
  test(`png: 8-bit ${name}, all filter types`, () => {
    const w = 7, h = 10;
    const rows = randomRows(h, w * ch, colorType + 1);
    const img = decodePng(encodePng({ width: w, height: h, colorType, bitDepth: 8, rows, bpp: ch }));
    assert.equal(img.channels, ch);
    assert.deepEqual([...img.data], rows.flatMap((r) => [...r]));
  });
}

test('png: 16-bit gray is reduced to its high byte', () => {
  const w = 5, h = 6;
  const rows = randomRows(h, w * 2, 9);
  const img = decodePng(encodePng({ width: w, height: h, colorType: 0, bitDepth: 16, rows, bpp: 2 }));
  assert.deepEqual([...img.data], rows.flatMap((r) => [...r].filter((_, i) => i % 2 === 0)));
});

test('png: 1-bit gray expands to 0/255', () => {
  const w = 10, h = 5;
  const bits = Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => (x + y) % 2));
  const rows = bits.map((r) => {
    const u = new Uint8Array(Math.ceil(w / 8));
    r.forEach((v, x) => { if (v) u[x >> 3] |= 0x80 >> (x & 7); });
    return u;
  });
  const img = decodePng(encodePng({ width: w, height: h, colorType: 0, bitDepth: 1, rows, bpp: 1 }));
  assert.deepEqual([...img.data], bits.flat().map((v) => v * 255));
});

test('png: palette with transparency → RGBA', () => {
  const palette = new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255]);
  const rows = [new Uint8Array([0, 1, 2]), new Uint8Array([2, 1, 0])];
  const img = decodePng(
    encodePng({ width: 3, height: 2, colorType: 3, bitDepth: 8, rows, bpp: 1, palette, trns: new Uint8Array([0]) })
  );
  assert.equal(img.channels, 4);
  assert.deepEqual([...img.data.subarray(0, 8)], [255, 0, 0, 0, 0, 255, 0, 255]);
});

test('toGrayscale + resizeImage (box average when shrinking)', () => {
  const rgb = { width: 1, height: 1, channels: 3, data: new Uint8Array([255, 255, 255]) };
  assert.deepEqual([...toGrayscale(rgb)], [255]);
  const src = new Uint8Array([0, 0, 100, 100, 0, 0, 100, 100, 50, 50, 200, 200, 50, 50, 200, 200]);
  assert.deepEqual([...resizeImage(src, 4, 4, 2, 2)], [0, 100, 50, 200]);
});

// ---------------------------------------------------------------- safetensors + inference
test('safetensors: round trip with metadata, aligned data', () => {
  const a = Float32Array.from([1.5, -2, 3.25, 0]);
  const b = Int32Array.from([7, -8]);
  const bytes = encodeSafetensors({ a: { data: a, shape: [2, 2] }, b: { data: b, shape: [2] } }, { note: 'hi' });
  const headerLen = new DataView(bytes.buffer).getUint32(0, true);
  assert.equal((8 + headerLen) % 8, 0);
  const { tensors, metadata } = decodeSafetensors(bytes);
  assert.equal(metadata.note, 'hi');
  assert.deepEqual([...tensors.a.data], [...a]);
  assert.deepEqual(tensors.a.shape, [2, 2]);
  assert.deepEqual([...tensors.b.data], [...b]);
});

test('safetensors: decodes a Node Buffer (fs.readFileSync) without reading wrong offsets', () => {
  const a = Float32Array.from([0.25, -1.5, 3]);
  const b = Float32Array.from([7, 8]);
  const bytes = encodeSafetensors({ a: { data: a, shape: [3] }, b: { data: b, shape: [2] } });
  // Inside a larger shared ArrayBuffer at a non-zero offset, like Node's pooled/file buffers
  const pool = new ArrayBuffer(bytes.length + 64);
  const buf = Buffer.from(pool, 24, bytes.length);
  buf.set(bytes);
  const { tensors } = decodeSafetensors(buf);
  assert.deepEqual([...tensors.a.data], [...a]);
  assert.deepEqual([...tensors.b.data], [...b]);
  const tmp = path.join(os.tmpdir(), `chittasutra-st-${process.pid}.safetensors`);
  fs.writeFileSync(tmp, bytes);
  const fromFile = decodeSafetensors(fs.readFileSync(tmp));
  fs.rmSync(tmp, { force: true });
  assert.deepEqual([...fromFile.tensors.b.data], [...b]);
});

test('safetensors: F16 tensors decode to Float32', () => {
  // values 1.0 (0x3c00), -2.0 (0xc000), 0.5 (0x3800)
  const header = JSON.stringify({ h: { dtype: 'F16', shape: [3], data_offsets: [0, 6] } });
  const hb = new TextEncoder().encode(header);
  const buf = new Uint8Array(8 + hb.length + 6);
  new DataView(buf.buffer).setUint32(0, hb.length, true);
  buf.set(hb, 8);
  buf.set([0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38], 8 + hb.length);
  assert.deepEqual([...decodeSafetensors(buf).tensors.h.data], [1, -2, 0.5]);
});

test('CortexClassifier matches FastCortexModel.forward (batch 1) after safetensors export', () => {
  const rng = createPrng(31);
  const model = new FastCortexModel({ inputDim: 20, hiddenDim: 16, outputDim: 5, numExperts: 6, topK: 2, useMemory: false }, rng);
  const arch = { inputDim: 20, hiddenDim: 16, outputDim: 5, numExperts: 6, topK: 2 };
  const bytes = encodeSafetensors(checkpointToTensors(model.toCheckpoint()), { architecture: JSON.stringify(arch) });
  const clf = CortexClassifier.fromSafetensors(bytes);
  for (let t = 0; t < 25; t++) {
    const x = Float32Array.from({ length: 20 }, () => (rng() < 0.3 ? 0 : rng()));
    const ref = model.forward(x, 1, false);
    const out = clf.predict(x);
    for (let k = 0; k < 5; k++) assert.ok(Math.abs(out.logits[k] - ref.pred[k]) < 1e-4, 'logits differ');
    assert.deepEqual(out.experts.map((e) => e.index), ref.selected.map((e) => e.index));
  }
});

test('CortexClassifier.setTopK changes experts used and validates its range', () => {
  const rng = createPrng(5);
  const model = new FastCortexModel({ inputDim: 12, hiddenDim: 8, outputDim: 3, numExperts: 4, topK: 2, useMemory: false }, rng);
  const arch = { inputDim: 12, hiddenDim: 8, outputDim: 3, numExperts: 4, topK: 2 };
  const clf = CortexClassifier.fromSafetensors(encodeSafetensors(checkpointToTensors(model.toCheckpoint()), { architecture: JSON.stringify(arch) }));
  const x = Float32Array.from({ length: 12 }, () => rng());
  for (const k of [1, 2, 3, 4]) {
    const out = clf.setTopK(k).predict(x);
    assert.equal(out.experts.length, k);
    assert.ok(Math.abs(out.experts.reduce((a, e) => a + e.weight, 0) - 1) < 1e-6);
    assert.equal(clf.activeParams(), 12 * 4 + 12 * 8 + 8 + k * (8 * 8 + 8) + 8 * 3 + 3);
  }
  assert.throws(() => clf.setTopK(0), RangeError);
  assert.throws(() => clf.setTopK(5), RangeError);
});

test('mnistNormalize: crops, fits into 20×20 and centres a drawing', () => {
  const W = 100;
  const gray = new Uint8Array(W * W);
  for (let y = 10; y < 40; y++) for (let x = 60; x < 70; x++) gray[y * W + x] = 255; // off-centre bar
  const out = mnistNormalize(gray, W, W);
  let mass = 0, cx = 0, cy = 0, minY = 28, maxY = -1;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const v = out[y * 28 + x];
    if (v > 0) { minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
    mass += v; cx += v * (x + 0.5); cy += v * (y + 0.5);
  }
  assert.equal(maxY - minY + 1, 20);
  assert.ok(Math.abs(cx / mass - 14) <= 1 && Math.abs(cy / mass - 14) <= 1);
  assert.equal(mnistNormalize(new Uint8Array(16), 4, 4), null);
});

// ---------------------------------------------------------------- Real Parquet (MNIST, if downloaded)
const mnistTest = path.join(root, 'tests/test_02_mnist/data/raw/test-00000-of-00001.parquet');

test('parquet: MNIST test split schema, labels and class counts', () => {
  if (!fs.existsSync(mnistTest)) return 'skip';
  const pq = ParquetFile.open(mnistTest);
  assert.equal(pq.numRows, 10000);
  assert.deepEqual(pq.columnNames(), ['image.bytes', 'image.path', 'label']);
  const labels = pq.readColumn('label');
  assert.deepEqual(labels.slice(0, 10), [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]);
  const counts = new Array(10).fill(0);
  for (const l of labels) counts[l]++;
  assert.deepEqual(counts, [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]);
});

test('datasets: Parquet → CortexDataset → .ogcd round trip', () => {
  if (!fs.existsSync(mnistTest)) return 'skip';
  const { dataset, info } = imageDatasetFromParquet(mnistTest, { limit: 200 });
  assert.equal(info.width * info.height, 784);
  assert.equal(dataset.count, 200);
  const tmp = path.join(os.tmpdir(), `chittasutra-roundtrip-${process.pid}.ogcd`);
  saveBinaryDataset(tmp, dataset);
  const back = loadBinaryDataset(tmp);
  fs.rmSync(tmp, { force: true });
  assert.deepEqual([...back.inputs], [...dataset.inputs]);
  assert.deepEqual([...back.targets], [...dataset.targets]);
});

console.log(`\n${passed} passed, ${skipped} skipped${process.exitCode ? ', some FAILED' : ''}`);
