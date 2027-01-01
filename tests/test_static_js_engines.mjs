import test from "node:test";
import assert from "node:assert/strict";

import { solveFooting } from "../docs/js/footing/solver.js";
import { encodeRgbaToPacked } from "../docs/js/vision/color_masks.js";
import { detectLayoutFromPacked } from "../docs/js/vision/layout_detector.js";
import { extractChartsFromPacked } from "../docs/js/vision/note_extractor.js";
import { extractYouTubeId, parseDifficultyHints } from "../docs/js/youtube.js";

function makeChart(items, mode = "single") {
  const notes = items.map((item, i) =>
    item.length === 2
      ? { id: `n_${String(i).padStart(4, "0")}`, lane: item[0], time_sec: item[1], end_sec: null, kind: "tap", confidence: 1.0, source: "auto" }
      : { id: `n_${String(i).padStart(4, "0")}`, lane: item[0], time_sec: item[1], end_sec: item[2], kind: "hold", confidence: 1.0, source: "auto" }
  );
  return {
    video_id: "test",
    playfield_id: mode === "single" ? "p1" : "double",
    label: mode === "single" ? "S18" : "D21",
    mode,
    scroll_segments: [],
    notes,
  };
}

test("JS footing solver: basic alternation, 90° twist, and 360° continuous spin", () => {
  // Basic alternation
  const basic = solveFooting(
    makeChart([[0, 1.0], [2, 1.2], [4, 1.4], [2, 1.6], [1, 1.8], [2, 2.0], [3, 2.2], [2, 2.4]], "single"),
    { preset: "standard" }
  );
  assert.equal(basic.summary.double_step_count, 0);
  const feet = basic.steps.map((s) => Object.values(s.assignments)[0].foot);
  for (let i = 1; i < feet.length; i++) assert.notEqual(feet[i], feet[i - 1]);

  // 360° continuous spin at fast spin tempo
  const spinChart = makeChart([[4, 0.85], [0, 1.0], [1, 1.15], [3, 1.30], [4, 1.45], [0, 1.60]], "single");
  const spinStd = solveFooting(spinChart, { preset: "standard" });
  assert.equal(spinStd.summary.double_step_count, 0);
  assert.ok(spinStd.summary.spin_count >= 1);
  assert.ok(spinStd.steps.some((s) => s.tags.includes("SPIN_360")));
  assert.ok(spinStd.steps.some((s) => s.tags.includes("BACK_180")));

  // low_twist refuses spin
  const spinLow = solveFooting(spinChart, { preset: "low_twist" });
  assert.equal(spinLow.summary.spin_count, 0);
  assert.equal(spinLow.summary.back_180_count, 0);
});

test("JS footing solver: brackets with toe/heel, hold pinning, double 10-panel, overrides & unresolved", () => {
  // 3-note bracket
  const plan3 = solveFooting(makeChart([[0, 1.0], [2, 1.0], [3, 1.0]], "single"), { preset: "standard" });
  assert.ok(plan3.steps[0].tags.includes("BRACKET"));
  assert.equal(plan3.steps[0].left_panels.length + plan3.steps[0].right_panels.length, 3);

  // Hold pinning
  const holdPlan = solveFooting(
    makeChart([[0, 1.0, 2.5], [2, 1.3], [3, 1.6], [4, 1.9]], "single"),
    { preset: "standard" }
  );
  const holdFoot = holdPlan.steps[0].assignments["n_0000"].foot;
  for (const st of holdPlan.steps.slice(1)) {
    assert.equal(st.assignments["n_0000"].foot, holdFoot);
    assert.equal(st.assignments["n_0000"].is_hold_continuation, true);
  }

  // Double traversal + center bridge bracket
  const dblPlan = solveFooting(
    makeChart(
      [[0, 1.0], [2, 1.2], [4, 1.4], [5, 1.6], [7, 1.8], [8, 2.0], [2, 2.4], [3, 2.4], [6, 2.4]],
      "double"
    ),
    { preset: "standard" }
  );
  assert.equal(dblPlan.summary.unresolved_count, 0);
  assert.equal(dblPlan.summary.double_step_count, 0);
  assert.ok(dblPlan.steps[dblPlan.steps.length - 1].tags.includes("BRACKET"));

  // Manual override
  const ovPlan = solveFooting(makeChart([[0, 1.0], [2, 1.2], [4, 1.4]], "single"), { preset: "standard" }, { n_0000: "R" });
  assert.equal(ovPlan.steps[0].assignments["n_0000"].foot, "R");

  // Impossible 5-note chord handled safely
  const imp = solveFooting(
    makeChart([[0, 1.0], [0, 1.5], [1, 1.5], [2, 1.5], [3, 1.5], [4, 1.5], [4, 2.0]], "single")
  );
  assert.equal(imp.summary.unresolved_count, 1);
  assert.ok(imp.steps[1].tags.includes("UNRESOLVED"));
});

test("JS vision pipeline: dual_single + irregular 2x tab-capture FPS resampling + taps & holds", () => {
  const W = 320;
  const H = 180;
  const LANE_RGB = [
    [30, 185, 245], // 0: blue/cyan
    [240, 50, 75],  // 1: red/magenta
    [245, 200, 35], // 2: yellow/orange
    [240, 50, 75],  // 3: red
    [30, 185, 245], // 4: blue
  ];

  const p1Expected = [
    { lane: 0, t: 1.5, end: null },
    { lane: 2, t: 1.85, end: null },
    { lane: 4, t: 2.2, end: null },
    { lane: 1, t: 2.55, end: null },
    { lane: 3, t: 2.9, end: null },
    { lane: 2, t: 3.3, end: 4.1 }, // hold!
  ];
  const p2Expected = [
    { lane: 4, t: 1.6, end: null },
    { lane: 3, t: 1.95, end: null },
    { lane: 2, t: 2.3, end: null },
    { lane: 1, t: 2.65, end: null },
    { lane: 0, t: 3.0, end: null },
    { lane: 0, t: 3.5, end: null },
    { lane: 4, t: 3.5, end: null }, // jump chord!
  ];

  const recY = Math.round(H * 0.14);
  const lw = Math.round(W * 0.062);
  const arrowR = Math.max(4, Math.round(lw * 0.42));
  const p1X = [0, 1, 2, 3, 4].map((k) => Math.round(W * 0.27) + (k - 2) * lw);
  const p2X = [0, 1, 2, 3, 4].map((k) => Math.round(W * 0.73) + (k - 2) * lw);
  const vyNorm = 1.05; // norm y / sec

  // Simulate irregular 2x tab-capture timestamps (~26-32 video fps, non-uniform dt!)
  const timestamps = [];
  let tCur = 0.0;
  let stepIdx = 0;
  while (tCur <= 5.0) {
    timestamps.push(tCur);
    tCur += 0.032 + (stepIdx % 3) * 0.004; // alternating 32ms, 36ms, 40ms jitter!
    stepIdx++;
  }

  const packedFrames = [];
  const grayThumbnails = [];
  const rgba = new Uint8Array(W * H * 4);

  const fillRect = (x0, y0, x1, y1, rgb) => {
    const lx0 = Math.max(0, Math.round(x0));
    const ly0 = Math.max(0, Math.round(y0));
    const lx1 = Math.min(W - 1, Math.round(x1));
    const ly1 = Math.min(H - 1, Math.round(y1));
    for (let y = ly0; y <= ly1; y++) {
      let p = (y * W + lx0) * 4;
      for (let x = lx0; x <= lx1; x++, p += 4) {
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
        rgba[p + 3] = 255;
      }
    }
  };

  for (let f = 0; f < timestamps.length; f++) {
    const t = timestamps[f];
    rgba.fill(18);

    // Static receptor white outlines
    for (const xs of [p1X, p2X]) {
      for (const cx of xs) {
        fillRect(cx - arrowR, recY - arrowR, cx + arrowR, recY + arrowR, [185, 185, 195]);
        fillRect(cx - arrowR + 2, recY - arrowR + 2, cx + arrowR - 2, recY + arrowR - 2, [35, 35, 42]);
      }
    }

    // Draw notes for both P1 and P2
    for (const [xs, notes] of [[p1X, p1Expected], [p2X, p2Expected]]) {
      for (const n of notes) {
        const cx = xs[n.lane];
        const rgb = LANE_RGB[n.lane];
        const yHead = recY + (n.t - t) * vyNorm * H;
        if (n.end != null) {
          const yTail = recY + (n.end - t) * vyNorm * H;
          const yStart = Math.max(recY, yHead);
          if (yTail > recY && yStart < H) {
            fillRect(cx - Math.max(2, arrowR >> 1), yStart, cx + Math.max(2, arrowR >> 1), yTail, rgb);
          }
        }
        if (yHead >= recY - 4 && yHead <= H + arrowR) {
          fillRect(cx - arrowR, yHead - arrowR, cx + arrowR, yHead + arrowR, rgb);
        }
      }
    }

    const keepGray = f % Math.max(1, Math.floor(timestamps.length / 40)) === 0;
    const gray = keepGray ? new Uint8Array(W * H) : null;
    const packed = encodeRgbaToPacked(rgba, W, H, null, gray);
    packedFrames.push(packed);
    if (gray) grayThumbnails.push(gray);
  }

  const layout = detectLayoutFromPacked({
    packedFrames,
    grayThumbnails,
    timestamps,
    width: W,
    height: H,
    durationSec: 5.0,
    difficultyHints: ["S16", "S19"],
  });

  assert.equal(layout.layout_type, "dual_single");
  assert.equal(layout.playfields.length, 2);
  assert.equal(layout.playfields[0].label, "S16");
  assert.equal(layout.playfields[1].label, "S19");
  assert.ok(Math.abs(layout.playfields[0].receptor_y - 0.14) < 0.035);

  const charts = extractChartsFromPacked({
    videoId: "syn_js",
    packedFrames,
    timestamps,
    width: W,
    height: H,
    layout,
  });

  // Verify every single note on P1 (including hold!) and P2 (including jump chord!)
  const matchAll = (expected, detected) => {
    assert.equal(detected.length, expected.length, `expected ${expected.length}, got ${JSON.stringify(detected)}`);
    for (const exp of expected) {
      const found = detected.find((d) => d.lane === exp.lane && Math.abs(d.time_sec - exp.t) < 0.045);
      assert.ok(found, `Missing note lane=${exp.lane} t=${exp.t} in ${JSON.stringify(detected)}`);
      if (exp.end != null) {
        assert.equal(found.kind, "hold");
        assert.ok(Math.abs(found.end_sec - exp.end) < 0.10, `Hold end mismatch: ${found.end_sec} vs ${exp.end}`);
      }
    }
  };

  matchAll(p1Expected, charts.p1.notes);
  matchAll(p2Expected, charts.p2.notes);
});

test("JS youtube URL & difficulty hint parsing", () => {
  assert.equal(extractYouTubeId("https://www.youtube.com/watch?v=i06GY6bV25s"), "i06GY6bV25s");
  assert.equal(extractYouTubeId("https://youtu.be/lA4elP80eIw?t=10"), "lA4elP80eIw");
  assert.equal(extractYouTubeId("aA69fvL3ldE"), "aA69fvL3ldE");
  assert.throws(() => extractYouTubeId("https://example.com/nope"));

  assert.deepEqual(parseDifficultyHints("[PUMP IT UP XX] Tropicanic (트로피카닉) S16, S19"), ["S16", "S19"]);
  assert.deepEqual(parseDifficultyHints("[PUMP IT UP XX] Tropicanic (트로피카닉) D21"), ["D21"]);
});

