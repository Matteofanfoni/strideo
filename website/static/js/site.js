// What every page does: the menu, the runner beside the name, the things that
// appear on the way down, and the runner who crosses the closing band.
import "./analytics.js";
import {
  INK,
  STRIDE,
  drawRunner,
  drawTrack,
  drawTrails,
  makeView,
  mix,
  prepare,
} from "./runner.js";

const root = document.documentElement;

// "still" means no movement: the visitor asked for less of it, or the
// animation library did not load. Everything is then simply on the page.
export const still = root.classList.contains("still") || !window.gsap;
root.classList.toggle("still", still);
if (!still) gsap.registerPlugin(ScrollTrigger);

const all = (selector) => [...document.querySelectorAll(selector)];

// ---- The menu on phones ----

const nav = document.getElementById("nav");
const menu = document.getElementById("menu");

function openMenu(open) {
  nav.classList.toggle("open", open);
  menu.setAttribute("aria-expanded", open);
  menu.textContent = open ? "Close" : "Menu";
}
menu.addEventListener("click", () => openMenu(!nav.classList.contains("open")));
document.addEventListener("click", (event) => {
  if (!event.target.closest(".top")) openMenu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !nav.classList.contains("open")) return;
  openMenu(false);
  menu.focus();
});

// ---- The runner beside the name ----

const logo = document.getElementById("logo-runner");
const logoRun = { x: 1.1, speed: 0 };

function drawLogo() {
  const [c, width, height] = prepare(logo);
  if (!width) return;
  const view = makeView((height * 0.9) / 1.84, logoRun.x, width * 0.52, height - 1);
  drawRunner(c, logoRun.x, view, { ink: "#fff", left: "#b9c8ff", right: "#fff" });
}

if (!still) {
  const push = (speed) => (logoRun.speed = Math.min(7, Math.max(logoRun.speed, speed)));
  let lastScroll = scrollY;
  addEventListener(
    "scroll",
    () => {
      push(1.5 + Math.abs(scrollY - lastScroll) * 0.08);
      lastScroll = scrollY;
    },
    { passive: true },
  );
  document.querySelector(".bar .logo").addEventListener("pointerenter", () => push(6));
  gsap.ticker.add((_time, milliseconds) => {
    if (!logoRun.speed) return;
    logoRun.x += (logoRun.speed * milliseconds) / 1000;
    logoRun.speed = logoRun.speed < 0.25 ? 0 : logoRun.speed * Math.exp(-milliseconds / 650);
    drawLogo();
  });
  push(7);
}

// ---- The runner who crosses the closing band ----

const crossings = all(".cross").map((canvas) => ({ canvas, progress: still ? 0.6 : 0 }));

// Draws a runner part of the way across a canvas. On the dark band the run
// stops before the edge; on a light page it goes all the way out.
export function drawCrossing(canvas, progress, onDark = true) {
  const [c, width, height] = prepare(canvas);
  if (!width) return;
  const ink = onDark ? "#fff" : INK;
  const start = STRIDE * 3; // so that a full trail already exists
  const view = makeView((height * 0.8) / 1.85, start, 0, height - 3);
  const wide = width / view.scale;
  const x = start + mix(-1.2, onDark ? wide * 0.76 : wide + 1.4, progress);
  drawTrack(c, view, width, ink);
  drawTrails(c, x - 20, x, view, 4, 14);
  drawRunner(c, x, view, { ink });
}

// ---- Things that appear on the way down ----

const REVEALED =
  "h2, .lead, .stack > p, .stack > .btn, .stack > .row, .reveal, .facts > div, .lists li, .ticks li";

// Sets this up for a part of the page. The Results page calls it again for the
// results it brings in.
export function reveal(part) {
  if (still) return;
  const within = (selector) => [...part.querySelectorAll(selector)];
  for (const section of within(".sec > .wrap")) {
    gsap.fromTo(
      section,
      { "--drawn": 0 },
      {
        "--drawn": 1,
        ease: "none",
        scrollTrigger: {
          trigger: section.parentElement,
          start: "top 98%",
          end: "top 55%",
          scrub: 0.4,
        },
      },
    );
  }
  for (const section of within(".sec")) {
    const items = [...section.querySelectorAll(REVEALED)].filter(
      (item) => !item.parentElement.closest(".reveal, .document"),
    );
    // Only see-through, not hidden: the Tab key must still reach them.
    gsap.set(items, { opacity: 0, y: 28 });
    ScrollTrigger.batch(items, {
      start: "top 90%",
      once: true,
      onEnter: (batch) =>
        gsap.to(batch, {
          opacity: 1,
          y: 0,
          duration: 0.6,
          ease: "power2.out",
          stagger: 0.07,
          overwrite: true,
        }),
    });
  }
  for (const bars of within(".bars")) {
    gsap.from(bars.querySelectorAll("u"), {
      scaleX: 0,
      duration: 1.1,
      ease: "power3.out",
      stagger: 0.12,
      scrollTrigger: { trigger: bars, start: "top 85%", once: true },
    });
  }
  for (const picture of within(".sec .wipe")) {
    gsap.fromTo(
      picture.querySelector("img"),
      { clipPath: "inset(0 100% 0 0)" },
      {
        clipPath: "inset(0 0% 0 0)",
        ease: "none",
        scrollTrigger: { trigger: picture, start: "top 85%", end: "top 25%", scrub: 0.4 },
      },
    );
  }
}

reveal(document);
if (!still) {
  for (const crossing of crossings) {
    gsap.to(crossing, {
      progress: 1,
      ease: "none",
      onUpdate: () => drawCrossing(crossing.canvas, crossing.progress),
      scrollTrigger: {
        trigger: crossing.canvas,
        start: "top 95%",
        end: "clamp(center 45%)",
        scrub: 0.5,
      },
    });
  }
  // The fonts change the height of the text, so the scroll points move too.
  document.fonts.ready.then(() => ScrollTrigger.refresh());
}

// ---- Draw again when the window changes size ----

const top = document.querySelector(".top");
new ResizeObserver(() => {
  root.style.setProperty("--bar-height", `${top.offsetHeight}px`);
  drawLogo();
  crossings.forEach(({ canvas, progress }) => drawCrossing(canvas, progress));
}).observe(top);
