// The home page's story: scrolling runs the runner, and each number is shown
// at the moment of the stride it measures.
import { still } from "./site.js";
import {
  CONTACT,
  HIP_HIGH,
  HIP_LOW,
  INK,
  PALE,
  STRIDE,
  clamp,
  drawFootprints,
  drawRunner,
  drawTrack,
  drawTrails,
  footprint,
  hipHeight,
  landing,
  makeView,
  mix,
  prepare,
} from "./runner.js";

const canvas = document.getElementById("story-canvas");
const numbers = [1, 2, 3, 4].map((i) => document.querySelector(`#chapter-${i} b`));

const STEP = 8; // the right-foot step the story looks at closely
const RUN_UP = landing(STEP);

const scene = {
  x: 0, // metres run
  camera: 0, // metre the camera looks at when it does not follow the runner
  follow: 1, // 1: the camera follows the runner. 0: it stays on `camera`
  centred: 0, // 1: that point is in the middle of the screen
  scale: 0, // pixels per metre
  trackAt: 0.88, // height of the track, as a share of the canvas
  counts: 0, // how visible the step numbers are
  closeUp: 0, // 1: only the footprints of this step are shown
  ruler: 0, // how visible the stride's measuring line is
  bounce: 0, // how visible the hip's path is
  bounceNumber: 0,
  entered: still ? 1 : 0, // the runner's entrance when the page opens
};

// The scale each part of the story uses on this screen, in pixels per metre.
function scales() {
  const { width: W, height: H } = canvas.getBoundingClientRect();
  const share = W > 900 ? (H < 640 ? 0.32 : 0.37) : 0.42;
  return {
    height: H,
    runnerAt: W > 900 ? 0.62 : 0.56, // where the runner stands across the screen
    whole: Math.min((H * share) / 1.8, W * 0.36),
    cadence: Math.min(W / (W > 700 ? 9.2 : 5.4), (H * 0.36) / 1.8),
    contact: Math.min(H * 0.56, W * 0.56),
    stride: Math.min(W / 6.2, (H * 0.4) / 1.8),
    bounce: Math.min(H * 0.62, W * 0.72),
  };
}

function show(number, share) {
  const { value, decimals } = number.dataset;
  number.textContent = (value * clamp(share)).toFixed(decimals);
}

function draw() {
  const [c, W, H] = prepare(canvas);
  if (!W) return;
  const { whole, runnerAt } = scales();
  scene.scale ||= whole;
  const x = scene.x - (1 - scene.entered) * ((W * runnerAt) / scene.scale + 1.5);
  const view = makeView(
    scene.scale,
    mix(scene.camera, scene.x, scene.follow),
    W * mix(runnerAt, 0.5, scene.centred),
    H * scene.trackAt,
  );
  const faded = (alpha, paint) => {
    if (alpha <= 0) return;
    c.globalAlpha = alpha;
    paint();
    c.globalAlpha = 1;
  };

  drawTrack(c, view, W);
  faded(scene.bounce, () => {
    c.fillStyle = "#e9ecf0";
    c.fillRect(0, view.Y(HIP_HIGH), W, (HIP_HIGH - HIP_LOW) * view.scale);
  });
  drawTrails(c, x - 14, x, view, clamp(view.scale * 0.035, 3, 9));
  drawFootprints(c, x, view, scene.closeUp > 0 && scene.ruler <= 0 ? STEP - 2 : -40);

  faded(scene.counts, () => {
    c.fillStyle = INK;
    c.font = `700 ${W > 700 ? 20 : 16}px "Source Sans 3", sans-serif`;
    c.textAlign = "center";
    for (let k = 1; k < STEP && landing(k) <= x; k++) {
      c.fillText(k, view.X(footprint(k)), view.Y(0) + 0.045 * view.scale + 30);
    }
  });
  faded(scene.ruler, () => {
    const from = view.X(footprint(STEP));
    const reached = Math.max(footprint(STEP), x + footprint(0));
    const to = view.X(Math.min(footprint(STEP + 2), reached));
    const y = view.Y(0) + 34;
    c.fillStyle = INK;
    c.fillRect(from, y, to - from, 3);
    c.fillRect(from - 1.5, y - 10, 3, 23);
    c.fillRect(to - 1.5, y - 10, 3, 23);
  });

  drawRunner(c, x, view);

  faded(scene.bounce, () => {
    c.strokeStyle = INK;
    c.lineWidth = 4;
    c.beginPath();
    for (let q = x - 8; q <= x; q += 0.04) c.lineTo(view.X(q), view.Y(hipHeight(q)));
    c.stroke();
    c.fillStyle = "#fff";
    c.beginPath();
    c.arc(view.X(x), view.Y(hipHeight(x)), 9, 0, 7);
    c.fill();
    c.stroke();
  });

  if (still) return;
  show(numbers[0], (x - 0.5) / (RUN_UP - 3.5));
  show(numbers[1], (x - RUN_UP) / CONTACT);
  show(numbers[2], (x - RUN_UP) / STRIDE);
  show(numbers[3], scene.bounceNumber);
}

// The story's timeline. Times are only relative to each other: the visitor's
// scrolling decides how fast they pass.
function tell(redraw) {
  scene.scale = scales().whole;
  const timeline = gsap.timeline({
    defaults: { ease: "none" },
    onUpdate: redraw,
    scrollTrigger: {
      trigger: "#story",
      start: () => `top ${document.querySelector(".top").offsetHeight}`,
      end: "bottom bottom",
      scrub: 0.5,
      invalidateOnRefresh: true,
    },
  });
  const enter = (chapter, time) =>
    timeline.fromTo(
      chapter,
      { autoAlpha: 0, y: 26 },
      { autoAlpha: 1, y: 0, duration: 0.5, ease: "power2.out" },
      time,
    );
  const leave = (chapter, time) =>
    timeline.to(chapter, { autoAlpha: 0, y: -26, duration: 0.4, ease: "power2.in" }, time);
  const run = (x, duration, time) => timeline.to(scene, { x, duration }, time);
  const move = (changes, time, duration = 1) =>
    timeline.to(scene, { duration, ease: "power1.inOut", ...changes }, time);

  // Cadence: eight steps, counted.
  leave(".opening", 0.35);
  timeline.to("#hint", { autoAlpha: 0, duration: 0.3 }, 0.1);
  run(RUN_UP - 0.35, 4, 0);
  move({ scale: () => scales().cadence, counts: 1 }, 0.4);
  enter("#chapter-1", 0.8);
  leave("#chapter-1", 3.75);

  // Ground contact: one foot, close up, from landing to leaving.
  timeline.set(scene, { camera: footprint(STEP) }, 3.9);
  move({ scale: () => scales().contact, follow: 0, counts: 0, closeUp: 1 }, 4, 0.9);
  enter("#chapter-2", 4.5);
  run(RUN_UP + CONTACT + 0.12, 2, 4.9);
  leave("#chapter-2", 7.2);

  // Stride length: measured to the same foot's next landing.
  move(
    { scale: () => scales().stride, camera: footprint(STEP + 1), centred: 1, ruler: 1, closeUp: 0 },
    7.1,
    0.9,
  );
  enter("#chapter-3", 7.7);
  run(RUN_UP + STRIDE + 0.45, 1.9, 7.6);
  leave("#chapter-3", 9.9);

  // Vertical oscillation: the hip's path.
  const end = RUN_UP + STRIDE * 3.2;
  run(end, 2.8, 9.7);
  move(
    {
      scale: () => scales().bounce,
      trackAt: () => 0.66 + (0.89 * scales().bounce) / scales().height,
      centred: 0,
      follow: 1,
      ruler: 0,
      bounce: 1,
    },
    9.7,
    0.9,
  );
  enter("#chapter-4", 10.5);
  timeline.to(scene, { bounceNumber: 1, duration: 1.2 }, 10.5);

  // Back out to the whole runner.
  move({ scale: () => scales().whole, trackAt: 0.88, bounce: 0 }, 12.4, 0.9);
  run(end + 3, 1, 12.5);
  timeline.to({}, { duration: 0.2 }, 13.4);
}

if (still) {
  scene.x = scene.camera = STRIDE * 2.1;
  document.fonts.ready.then(draw);
  new ResizeObserver(() => {
    scene.scale = scales().whole;
    draw();
  }).observe(canvas);
} else {
  let changed = true;
  const redraw = () => (changed = true);
  tell(redraw);
  gsap.to(scene, { entered: 1, duration: 2.2, ease: "power1.out", onUpdate: redraw });
  new ResizeObserver(redraw).observe(canvas);
  document.fonts.ready.then(redraw);
  gsap.ticker.add(() => {
    if (!changed) return;
    changed = false;
    draw();
  });
}
