/**
 * ChittaSutra I/O — Thrift Compact Protocol reader (zero dependencies).
 *
 * Generic, schema-less decoder for the Apache Thrift *compact* binary protocol,
 * which Parquet uses for its file footer and page headers. Structs decode to
 * plain objects keyed by numeric field id, so any Thrift-based format can be
 * read without generated code:
 *
 *   const r = new ThriftCompactReader(bytes, offset);
 *   const meta = r.readStruct();   // { 1: 2, 2: [ {...}, ... ], 3: 60000, ... }
 *   r.pos;                         // byte offset just after the struct
 *
 * Integers that do not fit in a JS number (> 2^53) are returned as BigInt.
 */

export const ThriftType = Object.freeze({
  STOP: 0,
  BOOLEAN_TRUE: 1,
  BOOLEAN_FALSE: 2,
  BYTE: 3,
  I16: 4,
  I32: 5,
  I64: 6,
  DOUBLE: 7,
  BINARY: 8,
  LIST: 9,
  SET: 10,
  MAP: 11,
  STRUCT: 12
});

const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);
const MIN_SAFE = BigInt(Number.MIN_SAFE_INTEGER);

export class ThriftCompactReader {
  /**
   * @param {Uint8Array} bytes
   * @param {number} [offset=0]
   */
  constructor(bytes, offset = 0) {
    this.bytes = bytes;
    this.pos = offset;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  readByte() {
    if (this.pos >= this.bytes.length) throw new Error('Thrift: unexpected end of data');
    return this.bytes[this.pos++];
  }

  /** Unsigned LEB128 varint as BigInt (handles full 64-bit range). */
  readVarBigInt() {
    let result = 0n;
    let shift = 0n;
    for (;;) {
      const b = this.readByte();
      result |= BigInt(b & 0x7f) << shift;
      if ((b & 0x80) === 0) return result;
      shift += 7n;
      if (shift > 70n) throw new Error('Thrift: varint too long');
    }
  }

  /** Unsigned varint as number (fast path for sizes and lengths). */
  readVarUint() {
    let result = 0;
    let mul = 1;
    for (let i = 0; i < 10; i++) {
      const b = this.readByte();
      result += (b & 0x7f) * mul;
      if ((b & 0x80) === 0) return result;
      mul *= 128;
    }
    throw new Error('Thrift: varint too long');
  }

  /** Zigzag-decoded signed varint (i16 / i32). */
  readZigZagInt() {
    const n = this.readVarUint();
    return n % 2 === 0 ? n / 2 : -(n + 1) / 2;
  }

  /** Zigzag-decoded signed 64-bit varint; Number when safe, otherwise BigInt. */
  readZigZagI64() {
    const n = this.readVarBigInt();
    const v = (n >> 1n) ^ -(n & 1n);
    return v <= MAX_SAFE && v >= MIN_SAFE ? Number(v) : v;
  }

  readDouble() {
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }

  /** Length-prefixed binary; returns a zero-copy subarray. */
  readBinary() {
    const len = this.readVarUint();
    const start = this.pos;
    this.pos += len;
    if (this.pos > this.bytes.length) throw new Error('Thrift: binary exceeds buffer');
    return this.bytes.subarray(start, this.pos);
  }

  /**
   * @param {number} type - ThriftType
   * @returns {any}
   */
  readValue(type) {
    switch (type) {
      case ThriftType.BOOLEAN_TRUE:
        return true;
      case ThriftType.BOOLEAN_FALSE:
        return false;
      case ThriftType.BYTE: {
        const b = this.readByte();
        return b > 127 ? b - 256 : b;
      }
      case ThriftType.I16:
      case ThriftType.I32:
        return this.readZigZagInt();
      case ThriftType.I64:
        return this.readZigZagI64();
      case ThriftType.DOUBLE:
        return this.readDouble();
      case ThriftType.BINARY:
        return this.readBinary();
      case ThriftType.LIST:
      case ThriftType.SET:
        return this.readList();
      case ThriftType.MAP:
        return this.readMap();
      case ThriftType.STRUCT:
        return this.readStruct();
      default:
        throw new Error(`Thrift: unsupported type ${type}`);
    }
  }

  readList() {
    const header = this.readByte();
    let size = header >> 4;
    const elemType = header & 0x0f;
    if (size === 15) size = this.readVarUint();
    const out = new Array(size);
    for (let i = 0; i < size; i++) {
      if (elemType === ThriftType.BOOLEAN_TRUE || elemType === ThriftType.BOOLEAN_FALSE) {
        out[i] = this.readByte() === 1;
      } else {
        out[i] = this.readValue(elemType);
      }
    }
    return out;
  }

  readMap() {
    const size = this.readVarUint();
    const out = new Map();
    if (size === 0) return out;
    const types = this.readByte();
    const kType = types >> 4;
    const vType = types & 0x0f;
    for (let i = 0; i < size; i++) out.set(this.readValue(kType), this.readValue(vType));
    return out;
  }

  /** @returns {Record<number, any>} struct fields keyed by Thrift field id */
  readStruct() {
    const out = {};
    let lastId = 0;
    for (;;) {
      const header = this.readByte();
      if (header === ThriftType.STOP) return out;
      const delta = header >> 4;
      const type = header & 0x0f;
      const id = delta === 0 ? this.readZigZagInt() : lastId + delta;
      lastId = id;
      out[id] = this.readValue(type);
    }
  }
}
