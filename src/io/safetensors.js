/**
 * ChittaSutra I/O — safetensors reader/writer (zero dependencies, Node + browser).
 *
 * safetensors is the standard weights format on Hugging Face: an 8-byte
 * little-endian header length, a JSON header describing every tensor
 * (dtype, shape, byte offsets) plus optional string metadata, then the raw
 * little-endian tensor bytes. It is safe to load (no code execution) and fast.
 *
 *   const bytes = encodeSafetensors({ 'enc.weight': { dtype: 'F32', shape: [784, 256], data } }, { format: 'chittasutra' });
 *   const { tensors, metadata } = decodeSafetensors(bytes);
 *   tensors['enc.weight'].data;   // Float32Array
 *
 * This module uses no Node APIs, so the same file works in browsers.
 * Spec: https://github.com/huggingface/safetensors
 */

const DTYPES = {
  F64: { bytes: 8, Array: Float64Array },
  F32: { bytes: 4, Array: Float32Array },
  F16: { bytes: 2, Array: null }, // decoded to Float32Array
  I64: { bytes: 8, Array: BigInt64Array },
  I32: { bytes: 4, Array: Int32Array },
  I16: { bytes: 2, Array: Int16Array },
  I8: { bytes: 1, Array: Int8Array },
  U8: { bytes: 1, Array: Uint8Array },
  BOOL: { bytes: 1, Array: Uint8Array }
};

const ARRAY_DTYPE = new Map([
  [Float64Array, 'F64'],
  [Float32Array, 'F32'],
  [BigInt64Array, 'I64'],
  [Int32Array, 'I32'],
  [Int16Array, 'I16'],
  [Int8Array, 'I8'],
  [Uint8Array, 'U8']
]);

/**
 * @param {Record<string, { data: ArrayBufferView, shape: number[], dtype?: string }>} tensors
 * @param {Record<string, string>} [metadata] - string → string only (per spec)
 * @returns {Uint8Array} complete .safetensors file
 */
export function encodeSafetensors(tensors, metadata = {}) {
  const names = Object.keys(tensors).sort();
  const header = {};
  if (Object.keys(metadata).length) {
    header.__metadata__ = Object.fromEntries(Object.entries(metadata).map(([k, v]) => [k, String(v)]));
  }

  let offset = 0;
  for (const name of names) {
    const t = tensors[name];
    const dtype = t.dtype ?? ARRAY_DTYPE.get(t.data.constructor);
    if (!dtype || !DTYPES[dtype]) throw new Error(`safetensors: unsupported data type for "${name}"`);
    if (dtype === 'F16') throw new Error('safetensors: writing F16 is not supported; pass Float32Array data');
    const count = t.shape.reduce((a, b) => a * b, 1);
    if (count !== t.data.length) {
      throw new Error(`safetensors: "${name}" has ${t.data.length} values but shape [${t.shape}] needs ${count}`);
    }
    const bytes = count * DTYPES[dtype].bytes;
    header[name] = { dtype, shape: t.shape, data_offsets: [offset, offset + bytes] };
    offset += bytes;
  }

  let json = JSON.stringify(header);
  // Pad the header with spaces so tensor data starts 8-byte aligned
  const pad = (8 - ((8 + new TextEncoder().encode(json).length) % 8)) % 8;
  json += ' '.repeat(pad);
  const headerBytes = new TextEncoder().encode(json);

  const out = new Uint8Array(8 + headerBytes.length + offset);
  const view = new DataView(out.buffer);
  view.setUint32(0, headerBytes.length, true);
  view.setUint32(4, 0, true);
  out.set(headerBytes, 8);

  const base = 8 + headerBytes.length;
  for (const name of names) {
    const t = tensors[name];
    const [start] = header[name].data_offsets;
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), base + start);
  }
  return out;
}

/**
 * @param {Uint8Array | ArrayBuffer} input - complete .safetensors file
 * @returns {{ tensors: Record<string, { dtype: string, shape: number[], data: ArrayBufferView }>, metadata: Record<string, string> }}
 */
export function decodeSafetensors(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = view.getUint32(0, true) + view.getUint32(4, true) * 2 ** 32;
  if (headerLen > bytes.length - 8) throw new Error('safetensors: header length exceeds file size');
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen)));
  const base = 8 + headerLen;

  const tensors = {};
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const spec = DTYPES[info.dtype];
    if (!spec) throw new Error(`safetensors: dtype ${info.dtype} of "${name}" is not supported`);
    const [start, end] = info.data_offsets;
    const count = info.shape.reduce((a, b) => a * b, 1);
    if (end - start !== count * spec.bytes) throw new Error(`safetensors: size mismatch for "${name}"`);
    // Copy into a fresh, aligned buffer (file offsets are not guaranteed to be aligned)
    // Uint8Array.prototype.slice always copies; Buffer#slice (from fs.readFileSync) returns a view instead
    const raw = Uint8Array.prototype.slice.call(bytes, base + start, base + end);
    let data;
    if (info.dtype === 'F16') {
      data = new Float32Array(count);
      const dv = new DataView(raw.buffer);
      for (let i = 0; i < count; i++) data[i] = halfToFloat(dv.getUint16(i * 2, true));
    } else {
      data = new spec.Array(raw.buffer, 0, count);
    }
    tensors[name] = { dtype: info.dtype, shape: info.shape, data };
  }
  return { tensors, metadata: header.__metadata__ ?? {} };
}

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x03ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}
