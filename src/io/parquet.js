/**
 * ChittaSutra I/O — Apache Parquet reader (zero dependencies).
 *
 * A small, readable Parquet decoder built only on Node built-ins (`node:fs`,
 * `node:zlib`). It covers what real-world ML datasets (for example Hugging Face
 * `datasets` exports written by Arrow/pandas) actually use:
 *
 *   - Physical types: BOOLEAN, INT32, INT64, INT96 (raw), FLOAT, DOUBLE,
 *     BYTE_ARRAY, FIXED_LEN_BYTE_ARRAY
 *   - Encodings: PLAIN, PLAIN_DICTIONARY / RLE_DICTIONARY, RLE (booleans)
 *   - Pages: DATA_PAGE (v1), DATA_PAGE_V2, DICTIONARY_PAGE
 *   - Codecs: UNCOMPRESSED, SNAPPY, GZIP, BROTLI, ZSTD (Node ≥ 22.15)
 *   - Nullable columns and nested structs (e.g. `image.bytes`)
 *
 * Not supported yet (a clear error is thrown): repeated/list columns, DELTA_*
 * and BYTE_STREAM_SPLIT encodings, LZO/LZ4 codecs.
 *
 * Usage:
 *   import { ParquetFile } from 'chittasutra/src/io/parquet.js';
 *   const pq = ParquetFile.open('train.parquet');
 *   pq.columnNames();                       // ['image.bytes', 'image.path', 'label']
 *   const labels = pq.readColumn('label');  // [5, 0, 4, ...]
 *   for (const rg of pq.rowGroups(['image.bytes', 'label'])) { ... }  // streaming-friendly
 *
 * Values: numbers for numeric types (INT64 beyond 2^53 → BigInt), strings for
 * UTF-8 columns, zero-copy Uint8Array views for binary columns, `null` for nulls.
 */

import fs from 'node:fs';
import zlib from 'node:zlib';
import { ThriftCompactReader } from './thrift-compact.js';
import { snappyUncompress } from './snappy.js';

export const ParquetType = Object.freeze({
  BOOLEAN: 0,
  INT32: 1,
  INT64: 2,
  INT96: 3,
  FLOAT: 4,
  DOUBLE: 5,
  BYTE_ARRAY: 6,
  FIXED_LEN_BYTE_ARRAY: 7
});

export const ParquetCodec = Object.freeze({
  UNCOMPRESSED: 0,
  SNAPPY: 1,
  GZIP: 2,
  LZO: 3,
  BROTLI: 4,
  LZ4: 5,
  ZSTD: 6,
  LZ4_RAW: 7
});

export const ParquetEncoding = Object.freeze({
  PLAIN: 0,
  PLAIN_DICTIONARY: 2,
  RLE: 3,
  BIT_PACKED: 4,
  DELTA_BINARY_PACKED: 5,
  DELTA_LENGTH_BYTE_ARRAY: 6,
  DELTA_BYTE_ARRAY: 7,
  RLE_DICTIONARY: 8,
  BYTE_STREAM_SPLIT: 9
});

const PageType = { DATA_PAGE: 0, INDEX_PAGE: 1, DICTIONARY_PAGE: 2, DATA_PAGE_V2: 3 };
const Repetition = { REQUIRED: 0, OPTIONAL: 1, REPEATED: 2 };

const TYPE_NAMES = Object.fromEntries(Object.entries(ParquetType).map(([k, v]) => [v, k]));
const CODEC_NAMES = Object.fromEntries(Object.entries(ParquetCodec).map(([k, v]) => [v, k]));
const ENCODING_NAMES = Object.fromEntries(Object.entries(ParquetEncoding).map(([k, v]) => [v, k]));

const MAGIC = 0x31524150; // 'PAR1' little-endian
const utf8 = new TextDecoder('utf-8');
const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);
const MIN_SAFE = BigInt(Number.MIN_SAFE_INTEGER);

/** Number of bits needed to store values 0..maxValue. */
function bitWidthFor(maxValue) {
  return maxValue === 0 ? 0 : 32 - Math.clz32(maxValue);
}

function readU32LE(buf, pos) {
  return (buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)) + buf[pos + 3] * 0x1000000;
}

/**
 * Decodes Parquet's RLE / bit-packing hybrid encoding.
 * Used for definition/repetition levels, dictionary indices and RLE booleans.
 * @param {Uint8Array} buf
 * @param {number} pos - start offset
 * @param {number} end - end offset (exclusive)
 * @param {number} bitWidth
 * @param {number} count - number of values to decode
 * @returns {Int32Array}
 */
export function decodeRleBitPackedHybrid(buf, pos, end, bitWidth, count) {
  const out = new Int32Array(count);
  if (count === 0) return out;
  const byteWidth = (bitWidth + 7) >> 3;
  const mask = bitWidth === 32 ? 0xffffffff : (1 << bitWidth) - 1;
  let i = 0;

  while (i < count) {
    if (pos >= end) throw new Error('Parquet: RLE/bit-packed data ended early');
    // varint run header
    let header = 0;
    let mul = 1;
    for (;;) {
      const b = buf[pos++];
      header += (b & 0x7f) * mul;
      if ((b & 0x80) === 0) break;
      mul *= 128;
    }

    if (header % 2 === 1) {
      // Bit-packed run: groups of 8 values, LSB-first
      const total = Math.floor(header / 2) * 8;
      const start = pos;
      let bitPos = 0;
      for (let k = 0; k < total && i < count; k++) {
        let byteIdx = start + (bitPos >> 3);
        let shift = bitPos & 7;
        // Gather up to 32 bits spanning 5 bytes
        let v = buf[byteIdx] >>> shift;
        let got = 8 - shift;
        while (got < bitWidth) {
          byteIdx++;
          v |= buf[byteIdx] << got;
          got += 8;
        }
        out[i++] = v & mask;
        bitPos += bitWidth;
      }
      pos = start + Math.floor(header / 2) * bitWidth;
    } else {
      // RLE run: one repeated value stored in ceil(bitWidth/8) bytes
      const run = Math.floor(header / 2);
      let v = 0;
      for (let b = 0; b < byteWidth; b++) v |= buf[pos + b] << (8 * b);
      pos += byteWidth;
      const stop = Math.min(count, i + run);
      while (i < stop) out[i++] = v;
    }
  }
  return out;
}

function decompress(codec, data, uncompressedSize) {
  switch (codec) {
    case ParquetCodec.UNCOMPRESSED:
      return data;
    case ParquetCodec.SNAPPY:
      return snappyUncompress(data, uncompressedSize);
    case ParquetCodec.GZIP:
      return new Uint8Array(zlib.gunzipSync(data));
    case ParquetCodec.BROTLI:
      return new Uint8Array(zlib.brotliDecompressSync(data));
    case ParquetCodec.ZSTD:
      if (typeof zlib.zstdDecompressSync !== 'function') {
        throw new Error('Parquet: ZSTD needs Node.js ≥ 22.15 (zlib.zstdDecompressSync)');
      }
      return new Uint8Array(zlib.zstdDecompressSync(data));
    default:
      throw new Error(`Parquet: codec ${CODEC_NAMES[codec] ?? codec} is not supported yet`);
  }
}

/** PLAIN-decodes `count` values of a column's physical type. */
function decodePlain(buf, pos, end, column, count) {
  const out = new Array(count);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  switch (column.type) {
    case ParquetType.BOOLEAN:
      for (let i = 0; i < count; i++) out[i] = ((buf[pos + (i >> 3)] >> (i & 7)) & 1) === 1;
      return out;
    case ParquetType.INT32:
      for (let i = 0; i < count; i++, pos += 4) out[i] = view.getInt32(pos, true);
      return out;
    case ParquetType.INT64:
      for (let i = 0; i < count; i++, pos += 8) {
        const v = view.getBigInt64(pos, true);
        out[i] = v <= MAX_SAFE && v >= MIN_SAFE ? Number(v) : v;
      }
      return out;
    case ParquetType.INT96:
      for (let i = 0; i < count; i++, pos += 12) out[i] = buf.subarray(pos, pos + 12);
      return out;
    case ParquetType.FLOAT:
      for (let i = 0; i < count; i++, pos += 4) out[i] = view.getFloat32(pos, true);
      return out;
    case ParquetType.DOUBLE:
      for (let i = 0; i < count; i++, pos += 8) out[i] = view.getFloat64(pos, true);
      return out;
    case ParquetType.BYTE_ARRAY:
      for (let i = 0; i < count; i++) {
        const len = readU32LE(buf, pos);
        pos += 4;
        if (pos + len > end) throw new Error('Parquet: BYTE_ARRAY value exceeds page');
        const bytes = buf.subarray(pos, pos + len);
        out[i] = column.isString ? utf8.decode(bytes) : bytes;
        pos += len;
      }
      return out;
    case ParquetType.FIXED_LEN_BYTE_ARRAY: {
      const w = column.typeLength;
      for (let i = 0; i < count; i++, pos += w) {
        const bytes = buf.subarray(pos, pos + w);
        out[i] = column.isString ? utf8.decode(bytes) : bytes;
      }
      return out;
    }
    default:
      throw new Error(`Parquet: physical type ${column.type} is not supported`);
  }
}

function decodeValues(buf, pos, end, encoding, column, count, dictionary) {
  switch (encoding) {
    case ParquetEncoding.PLAIN:
      return decodePlain(buf, pos, end, column, count);
    case ParquetEncoding.PLAIN_DICTIONARY:
    case ParquetEncoding.RLE_DICTIONARY: {
      if (!dictionary) throw new Error(`Parquet: dictionary page missing for ${column.name}`);
      const bitWidth = buf[pos];
      const idx = decodeRleBitPackedHybrid(buf, pos + 1, end, bitWidth, count);
      const out = new Array(count);
      for (let i = 0; i < count; i++) out[i] = dictionary[idx[i]];
      return out;
    }
    case ParquetEncoding.RLE: {
      if (column.type !== ParquetType.BOOLEAN) break;
      const len = readU32LE(buf, pos);
      const bits = decodeRleBitPackedHybrid(buf, pos + 4, pos + 4 + len, 1, count);
      return Array.from(bits, (b) => b === 1);
    }
    default:
      break;
  }
  throw new Error(
    `Parquet: encoding ${ENCODING_NAMES[encoding] ?? encoding} for column ${column.name} is not supported yet`
  );
}

/** Flattens the Thrift schema list into leaf column descriptors. */
function buildLeafColumns(schemaElements) {
  const leaves = [];
  let index = 1; // element 0 is the root

  function visit(parentPath, parentDef, parentRep) {
    const el = schemaElements[index++];
    const name = utf8.decode(el[4]);
    const repetition = el[3] ?? Repetition.REQUIRED;
    const maxDef = parentDef + (repetition !== Repetition.REQUIRED ? 1 : 0);
    const maxRep = parentRep + (repetition === Repetition.REPEATED ? 1 : 0);
    const path = [...parentPath, name];
    const numChildren = el[5] ?? 0;

    if (numChildren > 0) {
      for (let c = 0; c < numChildren; c++) visit(path, maxDef, maxRep);
      return;
    }
    const logical = el[10];
    leaves.push({
      name: path.join('.'),
      path,
      type: el[1],
      typeName: TYPE_NAMES[el[1]],
      typeLength: el[2] ?? 0,
      maxDef,
      maxRep,
      // converted_type UTF8 = 0, JSON = 19; logicalType STRING = field 1, JSON = field 7
      isString: el[6] === 0 || el[6] === 19 || (logical && (logical[1] !== undefined || logical[7] !== undefined))
    });
  }

  const rootChildren = schemaElements[0][5] ?? 0;
  for (let c = 0; c < rootChildren; c++) visit([], 0, 0);
  return leaves;
}

export class ParquetFile {
  /**
   * Opens a Parquet file from disk (the whole file is read into memory).
   * @param {string} filePath
   */
  static open(filePath) {
    return new ParquetFile(new Uint8Array(fs.readFileSync(filePath)));
  }

  /** @param {Uint8Array} bytes - complete Parquet file contents */
  constructor(bytes) {
    if (!(bytes instanceof Uint8Array)) throw new TypeError('ParquetFile expects a Uint8Array');
    const n = bytes.length;
    if (n < 12 || readU32LE(bytes, 0) !== MAGIC || readU32LE(bytes, n - 4) !== MAGIC) {
      throw new Error('Parquet: not a Parquet file (missing PAR1 magic)');
    }
    const footerLen = readU32LE(bytes, n - 8);
    const footerStart = n - 8 - footerLen;
    if (footerStart < 4) throw new Error('Parquet: corrupt footer length');

    const meta = new ThriftCompactReader(bytes, footerStart).readStruct();
    this.bytes = bytes;
    this.version = meta[1];
    this.numRows = Number(meta[3]);
    this.createdBy = meta[6] ? utf8.decode(meta[6]) : null;
    this.columns = buildLeafColumns(meta[2]);
    this._columnByName = new Map(this.columns.map((c) => [c.name, c]));

    this.rowGroupMeta = (meta[4] ?? []).map((rg) => {
      const chunks = new Map();
      for (const chunk of rg[1]) {
        const md = chunk[3];
        if (!md) throw new Error('Parquet: column chunks stored in external files are not supported');
        chunks.set(md[3].map((p) => utf8.decode(p)).join('.'), md);
      }
      return { numRows: Number(rg[3]), chunks };
    });
  }

  /** @returns {string[]} dotted leaf column names, e.g. 'image.bytes' */
  columnNames() {
    return this.columns.map((c) => c.name);
  }

  get numRowGroups() {
    return this.rowGroupMeta.length;
  }

  /** Human-readable summary of schema, codecs and encodings. */
  describe() {
    const first = this.rowGroupMeta[0];
    return {
      numRows: this.numRows,
      numRowGroups: this.numRowGroups,
      createdBy: this.createdBy,
      columns: this.columns.map((c) => {
        const md = first?.chunks.get(c.name);
        return {
          name: c.name,
          type: c.typeName,
          nullable: c.maxDef > 0,
          repeated: c.maxRep > 0,
          string: Boolean(c.isString),
          codec: md ? CODEC_NAMES[md[4]] : null,
          encodings: md ? md[2].map((e) => ENCODING_NAMES[e] ?? e) : []
        };
      })
    };
  }

  _column(name) {
    const col = this._columnByName.get(name);
    if (!col) {
      throw new Error(`Parquet: unknown column "${name}". Available: ${this.columnNames().join(', ')}`);
    }
    if (col.maxRep > 0) {
      throw new Error(`Parquet: repeated (list) column "${name}" is not supported yet`);
    }
    return col;
  }

  /**
   * Decodes one column chunk of one row group.
   * @returns {any[]} one value (or null) per row
   */
  _readChunk(column, md, numRows) {
    const bytes = this.bytes;
    const codec = md[4];
    const totalValues = Number(md[5]);
    const dictOffset = md[11] !== undefined ? Number(md[11]) : 0;
    const dataOffset = Number(md[9]);
    let pos = dictOffset > 0 && dictOffset < dataOffset ? dictOffset : dataOffset;
    const end = pos + Number(md[7]);
    const defWidth = bitWidthFor(column.maxDef);

    const out = new Array(numRows);
    let filled = 0;
    let seen = 0;
    let dictionary = null;

    while (seen < totalValues && pos < end) {
      const reader = new ThriftCompactReader(bytes, pos);
      const ph = reader.readStruct();
      pos = reader.pos;
      const pageType = ph[1];
      const uncompressedSize = ph[2];
      const compressedSize = ph[3];
      const page = bytes.subarray(pos, pos + compressedSize);
      pos += compressedSize;

      if (pageType === PageType.DICTIONARY_PAGE) {
        const raw = decompress(codec, page, uncompressedSize);
        dictionary = decodePlain(raw, 0, raw.length, column, ph[7][1]);
        continue;
      }

      let n;
      let defs = null;
      let values;

      if (pageType === PageType.DATA_PAGE) {
        const dh = ph[5];
        n = dh[1];
        const raw = decompress(codec, page, uncompressedSize);
        let p = 0;
        if (column.maxDef > 0) {
          const len = readU32LE(raw, p);
          defs = decodeRleBitPackedHybrid(raw, p + 4, p + 4 + len, defWidth, n);
          p += 4 + len;
        }
        const nonNull = defs ? countEqual(defs, column.maxDef) : n;
        values = decodeValues(raw, p, raw.length, dh[2], column, nonNull, dictionary);
      } else if (pageType === PageType.DATA_PAGE_V2) {
        const dh = ph[8];
        n = dh[1];
        const defLen = dh[5] ?? 0;
        const repLen = dh[6] ?? 0;
        const isCompressed = dh[7] !== false;
        if (column.maxDef > 0) {
          defs = decodeRleBitPackedHybrid(page, repLen, repLen + defLen, defWidth, n);
        }
        const body = page.subarray(repLen + defLen);
        const raw = isCompressed
          ? decompress(codec, body, uncompressedSize - repLen - defLen)
          : body;
        const nonNull = defs ? countEqual(defs, column.maxDef) : n;
        values = decodeValues(raw, 0, raw.length, dh[4], column, nonNull, dictionary);
      } else {
        continue; // index pages carry no row data
      }

      let vi = 0;
      for (let i = 0; i < n; i++) {
        out[filled++] = defs && defs[i] !== column.maxDef ? null : values[vi++];
      }
      seen += n;
    }

    if (filled !== numRows) {
      throw new Error(`Parquet: column ${column.name} decoded ${filled} rows, expected ${numRows}`);
    }
    return out;
  }

  /**
   * Reads one row group.
   * @param {number} index
   * @param {string[]} [names] - columns to read (default: all supported columns)
   * @returns {{ numRows: number, columns: Record<string, any[]> }}
   */
  readRowGroup(index, names = this.columnNames()) {
    const rg = this.rowGroupMeta[index];
    if (!rg) throw new RangeError(`Parquet: row group ${index} out of range`);
    const columns = {};
    for (const name of names) {
      const col = this._column(name);
      columns[name] = this._readChunk(col, rg.chunks.get(name), rg.numRows);
    }
    return { numRows: rg.numRows, columns };
  }

  /**
   * Iterates row groups one at a time (keeps peak memory low for big files).
   * @param {string[]} [names]
   */
  *rowGroups(names = this.columnNames()) {
    for (let i = 0; i < this.rowGroupMeta.length; i++) yield this.readRowGroup(i, names);
  }

  /**
   * Reads a whole column across all row groups.
   * @param {string} name
   * @returns {any[]}
   */
  readColumn(name) {
    const col = this._column(name);
    const out = new Array(this.numRows);
    let offset = 0;
    for (const rg of this.rowGroupMeta) {
      const part = this._readChunk(col, rg.chunks.get(name), rg.numRows);
      for (let i = 0; i < part.length; i++) out[offset + i] = part[i];
      offset += part.length;
    }
    return out;
  }

  /**
   * Reads several whole columns.
   * @param {string[]} [names]
   * @returns {Record<string, any[]>}
   */
  readColumns(names = this.columnNames()) {
    return Object.fromEntries(names.map((n) => [n, this.readColumn(n)]));
  }
}

function countEqual(levels, target) {
  let c = 0;
  for (let i = 0; i < levels.length; i++) if (levels[i] === target) c++;
  return c;
}

/**
 * Convenience one-shot reader.
 * @param {string | Uint8Array} source - file path or file bytes
 * @param {{ columns?: string[] }} [opts]
 * @returns {{ numRows: number, columns: Record<string, any[]> }}
 */
export function readParquet(source, opts = {}) {
  const file = typeof source === 'string' ? ParquetFile.open(source) : new ParquetFile(source);
  return { numRows: file.numRows, columns: file.readColumns(opts.columns) };
}
