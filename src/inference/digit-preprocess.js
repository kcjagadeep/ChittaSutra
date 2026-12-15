/**
 * ChittaSutra inference — MNIST-style preprocessing for hand-drawn digits (zero dependencies).
 *
 * MNIST digits were made by fitting each digit into a 20×20 box (keeping its
 * aspect ratio), then placing it in a 28×28 image so that its centre of mass
 * sits in the middle. A digit drawn on a big canvas has to go through the same
 * steps, or the model sees something unlike its training data.
 *
 *   const pixels = mnistNormalize(gray, width, height);   // Float32Array 784, values 0..1
 *
 * `gray` is any-size 8-bit grayscale with a white digit on black (0 = background).
 * No DOM or canvas APIs are used, so this also runs in Node and Web Workers.
 */

/**
 * @param {Uint8Array | Uint8ClampedArray | number[]} gray - width*height, 0..255, white ink on black
 * @param {number} width
 * @param {number} height
 * @param {{ size?: number, box?: number, threshold?: number }} [opts]
 * @returns {Float32Array | null} size*size values in 0..1, or null if nothing is drawn
 */
export function mnistNormalize(gray, width, height, opts = {}) {
  const size = opts.size ?? 28;
  const box = opts.box ?? 20;
  const threshold = opts.threshold ?? 10;

  // 1. Bounding box of the ink
  let x0 = width;
  let y0 = height;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (gray[y * width + x] > threshold) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;

  // 2. Area-average the crop into a box×box-fitting patch, keeping aspect ratio
  const scale = box / Math.max(bw, bh);
  const pw = Math.max(1, Math.round(bw * scale));
  const ph = Math.max(1, Math.round(bh * scale));
  const patch = new Float32Array(pw * ph);
  for (let py = 0; py < ph; py++) {
    const sy0 = y0 + (py * bh) / ph;
    const sy1 = y0 + ((py + 1) * bh) / ph;
    for (let px = 0; px < pw; px++) {
      const sx0 = x0 + (px * bw) / pw;
      const sx1 = x0 + ((px + 1) * bw) / pw;
      let sum = 0;
      let area = 0;
      for (let sy = Math.floor(sy0); sy < Math.ceil(sy1); sy++) {
        const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
        if (wy <= 0) continue;
        for (let sx = Math.floor(sx0); sx < Math.ceil(sx1); sx++) {
          const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
          if (wx <= 0) continue;
          sum += gray[sy * width + sx] * wx * wy;
          area += wx * wy;
        }
      }
      patch[py * pw + px] = area ? sum / area : 0;
    }
  }

  // 3. Centre of mass of the patch
  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let py = 0; py < ph; py++) {
    for (let px = 0; px < pw; px++) {
      const v = patch[py * pw + px];
      mass += v;
      cx += v * (px + 0.5);
      cy += v * (py + 0.5);
    }
  }
  cx = mass ? cx / mass : pw / 2;
  cy = mass ? cy / mass : ph / 2;

  // 4. Paste so the centre of mass lands at the image centre (integer shift, like MNIST)
  const out = new Float32Array(size * size);
  const ox = Math.round(size / 2 - cx);
  const oy = Math.round(size / 2 - cy);
  for (let py = 0; py < ph; py++) {
    const ty = py + oy;
    if (ty < 0 || ty >= size) continue;
    for (let px = 0; px < pw; px++) {
      const tx = px + ox;
      if (tx < 0 || tx >= size) continue;
      out[ty * size + tx] = Math.min(1, patch[py * pw + px] / 255);
    }
  }
  return out;
}
