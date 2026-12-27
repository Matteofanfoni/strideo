// The film page: the plan of the track seen from above, and the checklist.
import { still } from "./site.js";
import { INK, LEFT, RIGHT, clamp, mix, prepare } from "./runner.js";

// ---- The plan. progress goes from 0 (only the lane) to 1 (all of it). ----

const canvas = document.getElementById("plan");
const plan = { progress: still ? 1 : 0 };

function drawPlan() {
  const [c, W, H] = prepare(canvas);
  if (!W) return;
  const farLine = H * 0.12;
  const nearLine = H * 0.32;
  const lane = (farLine + nearLine) / 2;
  const middle = W / 2;
  const phone = H * 0.86;
  const opened = clamp(plan.progress * 1.6);
  const seen = Math.min(W * 0.4, H * 0.72) * opened; // half the track in the picture

  // What the phone sees.
  c.fillStyle = "#eef0f3";
  c.beginPath();
  c.moveTo(middle, phone);
  c.lineTo(middle - seen, farLine + 2);
  c.lineTo(middle + seen, farLine + 2);
  c.fill();

  // The lane.
  c.fillStyle = INK;
  c.fillRect(0, farLine, W, 2);
  c.fillRect(0, nearLine, W, 2);
  c.fillRect(middle - seen, farLine, 2 * seen, 5);

  // The distance from the phone to the lane.
  c.strokeStyle = INK;
  c.lineWidth = 3;
  c.setLineDash([9, 8]);
  c.beginPath();
  c.moveTo(middle, phone);
  c.lineTo(middle, mix(phone, lane, opened));
  c.stroke();
  c.setLineDash([]);

  // The runner's feet.
  const size = H / 20;
  const reach = seen * 1.25;
  for (let k = 0; k < 26; k++) {
    const x = middle - reach + k * size * 2.32;
    if (x > mix(middle - reach, middle + reach, plan.progress)) break;
    c.fillStyle = k & 1 ? LEFT : RIGHT;
    c.beginPath();
    c.ellipse(x, lane + (k & 1 ? -5 : 5), size * 0.34, size * 0.15, 0, 0, 7);
    c.fill();
  }

  // The phone.
  c.fillStyle = INK;
  c.beginPath();
  c.roundRect(middle - 31, phone - 6, 62, 36, 7);
  c.fill();
}

new ResizeObserver(drawPlan).observe(canvas);
if (!still) {
  gsap.to(plan, {
    progress: 1,
    duration: 1.8,
    delay: 0.3,
    ease: "power2.inOut",
    onUpdate: drawPlan,
  });
}

// ---- The checklist ----

const boxes = [...document.querySelectorAll(".ticks input")];
const ticked = document.getElementById("ticked");

function count() {
  const done = boxes.filter((box) => box.checked).length;
  ticked.textContent =
    done === boxes.length ? "All set. Go and film." : `${done} of ${boxes.length} done`;
}
boxes.forEach((box) => box.addEventListener("change", count));
count(); // a browser keeps the ticks when the page is reloaded

document.querySelector('a[href="#checklist"]').addEventListener("click", (event) => {
  if (still) return;
  event.preventDefault();
  document.getElementById("checklist").scrollIntoView({ behavior: "smooth" });
});
