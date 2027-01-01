// PIU 5-panel color cycle per pad:
// 0: DL (↙) blue (1), 1: UL (↖) red (2), 2: C (●) yellow (3), 3: UR (↗) red (2), 4: DR (↘) blue (1)
export const LANE_COLOR_CLASS = [1, 2, 3, 2, 1];

export function laneColorClass(lane) {
  return LANE_COLOR_CLASS[lane % 5];
}

/**
 * Encode an RGBA ImageData buffer (w x h) into a compact 1-byte-per-pixel PIU color buffer:
 *   bits 6..7: color class (0=none, 1=blue/teal, 2=red/magenta, 3=yellow/orange)
 *   bits 0..5: quantized score 0..63
 * Optionally also writes luminance (Uint8Array) when outGray is provided.
 */
export function encodeRgbaToPacked(rgba, width, height, outPacked = null, outGray = null) {
  const n = width * height;
  const packed = outPacked || new Uint8Array(n);

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];

    if (outGray) {
      outGray[i] = (77 * r + 150 * g + 29 * b) >> 8;
    }

    const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
    if (maxC < 52) {
      packed[i] = 0;
      continue;
    }
    const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
    // Pure-white receptor flash core (min(R,G,B) > 199 => s < 0.22, disjoint from colored arrows)
    // packed into unused class-0 bits 0..5.
    const whiteScore = minC > 199 ? Math.min(63, Math.round(((minC - 199) / 51) * 63)) : 0;
    const delta = maxC - minC;
    if (delta === 0) {
      packed[i] = whiteScore;
      continue;
    }

    const s = delta / maxC;
    if (s < 0.25) {
      packed[i] = whiteScore;
      continue;
    }

    // OpenCV-equivalent Hue in [0, 180)
    let h;
    if (maxC === r) {
      h = 30 * (((g - b) / delta) % 6);
    } else if (maxC === g) {
      h = 30 * ((b - r) / delta + 2);
    } else {
      h = 30 * ((r - g) / delta + 4);
    }
    if (h < 0) h += 180;

    const v = maxC / 255.0;
    const svGate =
      Math.min(1.0, (s - 0.25) / 0.42) * Math.min(1.0, (v - 0.20) / 0.45);
    if (svGate <= 0.02) {
      packed[i] = whiteScore;
      continue;
    }

    // Exact tuned PIU XX / Phoenix hue ranges matching color_masks.py
    const blueDist = Math.abs(h - 103.0);
    const blue = Math.max(0, Math.min(1, 1.0 - Math.max(0, blueDist - 18.0) / 10.0)) * svGate;

    const redLow = Math.max(0, Math.min(1, 1.0 - Math.max(0, h - 6.0) / 5.0));
    const redHigh = Math.max(0, Math.min(1, 1.0 - Math.max(0, 180.0 - h - 20.0) / 10.0));
    const red = Math.max(redLow, redHigh) * svGate;

    const yellowDist = Math.abs(h - 23.0);
    const yellow = Math.max(0, Math.min(1, 1.0 - Math.max(0, yellowDist - 10.0) / 8.0)) * svGate;

    let cls = 0;
    let best = 0.06;
    if (blue > best) {
      best = blue;
      cls = 1;
    }
    if (red > best) {
      best = red;
      cls = 2;
    }
    if (yellow > best) {
      best = yellow;
      cls = 3;
    }

    packed[i] = cls === 0 ? whiteScore : (cls << 6) | Math.min(63, Math.round(best * 63));
  }
  return packed;
}
