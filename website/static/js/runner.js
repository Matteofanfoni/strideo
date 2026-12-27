// Draws the runner. Everything is in metres: x is the distance run, y is the
// height above the track. A "view" turns metres into pixels on one canvas.
import { STRIDE_DATA } from "./stride-data.js";

export const STRIDE = 4.64; // metres from one landing to the next, same foot
export const CONTACT = STRIDE * STRIDE_DATA.cf; // distance covered while a foot is down

// The colours come from the list at the top of css/style.css.
const css = getComputedStyle(document.documentElement);
const colour = (name) => css.getPropertyValue(name).trim();
export const INK = colour("--ink");
export const LEFT = colour("--left");
export const RIGHT = colour("--right");
export const PALE = colour("--pale");

export const mix = (a, b, t) => a + (b - a) * t;
export const clamp = (v, low = 0, high = 1) => Math.max(low, Math.min(high, v));

// ---- Where the body is ----

const blend = (a, b, t) => (Array.isArray(a) ? a.map((v, i) => blend(v, b[i], t)) : mix(a, b, t));

// Reads a table of the stride at any phase (1 = one whole stride).
function readAt(table, phase) {
  const position = (((phase % 1) + 1) % 1) * STRIDE_DATA.n;
  const i = Math.floor(position);
  return blend(table[i % STRIDE_DATA.n], table[(i + 1) % STRIDE_DATA.n], position - i);
}

export const hipHeight = (x) => readAt(STRIDE_DATA.hip, x / STRIDE);
export const HIP_LOW = Math.min(...STRIDE_DATA.hip);
export const HIP_HIGH = Math.max(...STRIDE_DATA.hip);

// The ankle's path, lightly smoothed so that the drawn line flows.
const ANKLE = 5;
const anklePath = STRIDE_DATA.J.map((_, i) => {
  let x = 0,
    y = 0,
    total = 0;
  for (let k = -6; k <= 6; k++) {
    const weight = Math.exp((-k * k) / 14);
    const joint = STRIDE_DATA.J[(i + k + STRIDE_DATA.n) % STRIDE_DATA.n][ANKLE];
    x += weight * (joint[0] + (k * STRIDE) / STRIDE_DATA.n);
    y += weight * joint[1];
    total += weight;
  }
  return [x / total, y / total];
});

function ankleAt(x, isLeft) {
  const [forward, height] = readAt(anklePath, x / STRIDE + (isLeft ? 0.5 : 0));
  return [x + forward, height];
}

// Step k lands after this distance. Even steps are the right foot.
export const landing = (k) => (k * STRIDE) / 2;
export const footprint = (k) => landing(k) + STRIDE_DATA.plant;

// ---- Canvas ----

// Matches the canvas to its size on the page and clears it.
export function prepare(canvas) {
  const box = canvas.getBoundingClientRect();
  const density = Math.min(2, devicePixelRatio || 1);
  const width = Math.round(box.width * density);
  const height = Math.round(box.height * density);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const c = canvas.getContext("2d");
  c.setTransform(density, 0, 0, density, 0, 0);
  c.clearRect(0, 0, box.width, box.height);
  return [c, box.width, box.height];
}

// scale: pixels per metre. camera: the metre shown at pixel centreX.
// trackY: the pixel height of the track.
export const makeView = (scale, camera, centreX, trackY) => ({
  scale,
  X: (x) => centreX + (x - camera) * scale,
  Y: (y) => trackY - y * scale,
});

// ---- Drawing ----

// A limb is two circles, one at each joint, joined by their tangents.
export function limb(c, a, b, radiusA, radiusB) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const spread = Math.acos(clamp((radiusA - radiusB) / length, -1, 1));
  c.beginPath();
  c.arc(a[0], a[1], radiusA, angle + spread, angle - spread + 2 * Math.PI);
  c.arc(b[0], b[1], radiusB, angle - spread, angle + spread);
  c.closePath();
  c.fill();
}

export function drawRunner(c, x, view, { ink = INK, left = LEFT, right = RIGHT } = {}) {
  const m = view.scale;
  const phase = x / STRIDE;
  const rightSide = readAt(STRIDE_DATA.J, phase);
  const leftSide = readAt(STRIDE_DATA.J, phase + 0.5);
  const pixel = (joint) => [view.X(x + joint[0]), view.Y(joint[1])];

  const arm = (side, paint) => {
    c.fillStyle = paint;
    const [shoulder, elbow, wrist] = side.slice(0, 3).map(pixel);
    limb(c, shoulder, elbow, 0.05 * m, 0.038 * m);
    limb(c, elbow, wrist, 0.038 * m, 0.028 * m);
  };
  const leg = (side, paint) => {
    c.fillStyle = paint;
    const [hip, knee, ankle, heel, toe] = side.slice(3).map(pixel);
    limb(c, hip, knee, 0.092 * m, 0.06 * m);
    limb(c, knee, ankle, 0.06 * m, 0.034 * m);
    limb(c, ankle, heel, 0.034 * m, 0.03 * m);
    limb(c, heel, toe, 0.034 * m, 0.022 * m);
    limb(c, ankle, toe, 0.032 * m, 0.022 * m);
  };
  const middle = (i) => [
    (rightSide[i][0] + leftSide[i][0]) / 2,
    (rightSide[i][1] + leftSide[i][1]) / 2,
  ];

  arm(leftSide, left);
  leg(leftSide, left);

  const shoulders = middle(0);
  const hips = middle(3);
  c.fillStyle = ink;
  limb(
    c,
    pixel([shoulders[0], shoulders[1] - 0.03]),
    pixel([hips[0], hips[1] + 0.03]),
    0.128 * m,
    0.1 * m,
  );
  const head = pixel(readAt(STRIDE_DATA.head, phase));
  limb(c, pixel(shoulders), head, 0.052 * m, 0.052 * m);
  c.beginPath();
  c.ellipse(head[0], head[1] - 0.02 * m, 0.098 * m, 0.122 * m, 0.12, 0, 7);
  c.fill();

  leg(rightSide, right);
  arm(rightSide, right);
}

// The line one foot has left behind, fading out over `fade` metres.
function drawTrail(c, from, to, view, isLeft, width, fade) {
  const step = Math.max(0.03, 3 / view.scale);
  const pieces = 12;
  c.strokeStyle = isLeft ? LEFT : RIGHT;
  c.lineWidth = width;
  c.lineJoin = "round";
  c.lineCap = "butt";
  for (let piece = 0; piece < pieces; piece++) {
    const start = Math.max(from, to - fade * (1 - piece / pieces));
    const end = to - fade * (1 - (piece + 1) / pieces);
    if (end <= start) continue;
    c.globalAlpha = (piece + 1) / pieces;
    c.beginPath();
    for (let i = Math.floor(start / step); ; i++) {
      const x = Math.min(end, i * step);
      const [footX, footY] = ankleAt(x, isLeft);
      c.lineTo(view.X(footX), view.Y(footY));
      if (x >= end) break;
    }
    c.stroke();
  }
  c.globalAlpha = 1;
}

export function drawTrails(c, from, to, view, width, fade = 9) {
  drawTrail(c, from, to, view, true, width, fade);
  drawTrail(c, from, to, view, false, width, fade);
}

export function drawTrack(c, view, width, ink = INK) {
  c.fillStyle = ink;
  c.fillRect(0, view.Y(0), width, 2);
}

// A mark for every step landed by distance x.
export function drawFootprints(c, x, view, firstStep) {
  for (let k = firstStep; k <= Math.floor(x / (STRIDE / 2)); k++) {
    const left = view.X(footprint(k) - 0.16);
    if (left < -200) continue;
    c.fillStyle = k & 1 ? LEFT : RIGHT;
    c.fillRect(left, view.Y(0) + 2, 0.32 * view.scale, Math.max(5, 0.045 * view.scale));
  }
}
