// The results player: the visitor's run as a drawing or as the video itself,
// with every foot contact on a timeline to jump to.
//
// It began as the Streamlit app's app/ui/contact_player.js. Each video frame
// and what is drawn on it go onto one canvas together, and the body's position
// is picked from the timestamp of the frame being painted, so the two always
// match. The <video> underneath only decodes; it is also the drawing's clock.
import { INK, LEFT, RIGHT, clamp, limb, mix } from "./runner.js";

const NAME = { L: "Left", R: "Right" };
const COLOUR = { L: LEFT, R: RIGHT };
const PAPER = "#fff";
const HALO = "rgba(11, 20, 35, 0.55)";
const FONT = '"Source Sans 3", sans-serif';
const START_SPEED = 0.25;
const FOLLOW_HEIGHT = 0.4; // share of the video's height shown when following

// Body points, by MediaPipe's numbers: left, then right.
const SHOULDER = [11, 12];
const ELBOW = [13, 14];
const WRIST = [15, 16];
const HIP = [23, 24];
const KNEE = [25, 26];
const ANKLE = [27, 28];
const HEEL = [29, 30];
const TOE = [31, 32];
const BONES = [
  [SHOULDER[0], SHOULDER[1]],
  [HIP[0], HIP[1]],
  ...[0, 1].flatMap((side) => [
    [SHOULDER[side], HIP[side]],
    [SHOULDER[side], ELBOW[side]],
    [ELBOW[side], WRIST[side]],
    [HIP[side], KNEE[side]],
    [KNEE[side], ANKLE[side]],
    [ANKLE[side], HEEL[side]],
    [ANKLE[side], TOE[side]],
    [HEEL[side], TOE[side]],
  ]),
];

const middle = (a, b) => a && b && [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const median = (values) => [...values].sort((a, b) => a - b)[values.length >> 1];

// Puts a player in `root` (the markup is in results_content.html).
// `address` is the video, `first` what engine.player_data gives.
export function createPlayer(root, address, first) {
  const $ = (selector) => root.querySelector(selector);
  const video = $("video");
  const canvas = $("canvas");
  const screen = $(".screen");
  const timeline = $(".timeline");
  const c = canvas.getContext("2d");

  let data = null;
  let start = 0; // first and last frame worth showing
  let end = 1;
  let current = 0;
  let target = null; // the frame being jumped to
  let ready = false;
  let dragging = false;
  let mode = "drawing";
  let follow = true;
  let skeleton = true;
  let centre = []; // where the runner is in each frame, across the picture
  let centreY = 0.5;
  let body = null; // what the drawing needs, in the video's pixels

  const point = (frame, number) => {
    const row = data.frames[frame];
    return (row && row[data.points.indexOf(number)]) || null;
  };
  const liftOff = (contact) => contact.to ?? contact.ic + 1;
  const landing = (contact) => Math.min(end, Math.ceil(contact.ic));
  const contactAt = (frame) =>
    data.contacts.findIndex((contact) => contact.ic <= frame && frame <= liftOff(contact));
  const say = (text) => {
    $(".message").hidden = !text;
    $(".message").textContent = text;
  };

  // ---- What follows from the data ----

  function study() {
    const count = data.frames.length;
    const [low, high] = data.window || [0, count - 1];
    start = Math.max(0, Math.round(low) - 4);
    end = Math.min(count - 1, Math.round(Math.max(high, ...data.contacts.map(liftOff))) + 4);

    const hips = data.frames.map((_, frame) => middle(point(frame, HIP[0]), point(frame, HIP[1])));
    const seen = hips.map((hip, frame) => hip && [frame, hip[0]]).filter(Boolean);
    centre = data.frames.map(() => 0.5);
    centreY = 0.5;
    if (seen.length > 1) {
      // A straight line plus the smoothed remainder, so that the view neither
      // shakes with the measurement nor lags behind the runner.
      const mean = (k) => seen.reduce((sum, p) => sum + p[k], 0) / seen.length;
      const [meanFrame, meanX] = [mean(0), mean(1)];
      const slope =
        seen.reduce((sum, p) => sum + (p[0] - meanFrame) * (p[1] - meanX), 0) /
        seen.reduce((sum, p) => sum + (p[0] - meanFrame) ** 2, 0);
      centre = data.frames.map((_, frame) => {
        let sum = 0;
        let total = 0;
        for (const [at, x] of seen) {
          const weight = Math.exp(-((at - frame) ** 2) / 288);
          sum += weight * (x - meanX - slope * (at - meanFrame));
          total += weight;
        }
        return meanX + slope * (frame - meanFrame) + (total > 1e-6 ? sum / total : 0);
      });
      centreY = median(hips.filter(Boolean).map((hip) => hip[1]));
    }

    // Where each contact landed: the toe (the heel, for a heel strike) on the
    // first frame it is down. One foot is on the ground then, so take the
    // lower one: left and right are sometimes swapped, and the named foot would
    // be the one in the air. A contact that the averages leave out gets no
    // mark, since its place is not reliable.
    for (const contact of data.contacts) {
      const frame = landing(contact);
      const feet = [0, 1]
        .map((side) => [point(frame, TOE[side]), point(frame, HEEL[side])])
        .filter(([toe, heel]) => toe && heel)
        .map(([toe, heel]) => ({ toe, heel, low: Math.max(toe[1], heel[1]) }))
        .sort((a, b) => b.low - a.low);
      const foot = feet[0];
      contact.at =
        foot && contact.used
          ? [(contact.strike === "heel" ? foot.heel : foot.toe)[0], foot.low]
          : null;
    }
  }

  // The runner's height and the ground, for the drawing. Needs the video's size.
  function measure() {
    const wide = video.videoWidth;
    const high = video.videoHeight;
    const lows = []; // the lower foot
    const legs = []; // hip to lower foot, about half of someone's height
    for (let frame = start; frame <= end; frame++) {
      const feet = [...TOE, ...HEEL].map((number) => point(frame, number)).filter(Boolean);
      const shoulders = middle(point(frame, SHOULDER[0]), point(frame, SHOULDER[1]));
      if (!feet.length || !shoulders) continue;
      const low = Math.max(...feet.map((foot) => foot[1])) * high;
      lows.push(low);
      legs.push(low - shoulders[1] * high);
    }
    if (!lows.length) return (body = null);
    const marks = data.contacts.filter((contact) => contact.at);
    const ground = marks.length
      ? median(marks.map((contact) => contact.at[1] * high))
      : [...lows].sort((a, b) => a - b)[Math.floor(lows.length * 0.8)];
    // Shoulders stand at about 82% of a person's height.
    const tall = median(legs) / 0.82;
    const paths = ANKLE.map((number) => smooth(number, wide, high));
    return (body = { wide, high, ground, tall, paths });
  }

  // An ankle's path, lightly smoothed so that the drawn line flows.
  function smooth(number, wide, high) {
    return data.frames.map((_, frame) => {
      let x = 0;
      let y = 0;
      let total = 0;
      for (let k = -3; k <= 3; k++) {
        const at = point(frame + k, number);
        if (!at) continue;
        const weight = Math.exp((-k * k) / 4);
        x += weight * at[0];
        y += weight * at[1];
        total += weight;
      }
      return total > 1 ? [(x / total) * wide, (y / total) * high] : null;
    });
  }

  // ---- Painting ----

  // Paints the frame that the video is on. `hint` is the browser's own idea of
  // the time, which can be one frame behind the picture, so the frame's own
  // timestamp is used wherever the browser gives it.
  function paint(hint) {
    if (!ready || !video.videoWidth || !canvas.width) return;
    let image = video;
    let time = hint;
    let frame = null;
    if (window.VideoFrame) {
      try {
        frame = new VideoFrame(video);
        const own = frame.timestamp / 1e6;
        if (Math.abs(own - hint) < 0.1) {
          image = frame;
          time = own;
        }
      } catch {
        // Keep the hint.
      }
    }
    current = clamp(Math.round(time * data.fps), 0, data.frames.length - 1);
    const density = canvas.width / screen.clientWidth;
    c.setTransform(density, 0, 0, density, 0, 0);
    if (mode === "video") paintVideo(image);
    else paintDrawing();
    frame?.close();
    if (target === null) report(current);
    if (!video.paused && current >= end) seek(start);
  }

  // A contact's mark shows while the foot is down. It stays afterwards when we
  // know that the camera did not move; otherwise it would slide off its place.
  const marked = (contact) =>
    contact.at && current >= contact.ic && (data.still || current <= liftOff(contact));

  // The part of the video on screen, as shares of its width and height.
  function part() {
    const wider = screen.clientWidth / screen.clientHeight / (video.videoWidth / video.videoHeight);
    let h = follow ? FOLLOW_HEIGHT : 1;
    let w = h * wider;
    if (w > 1) [h, w] = [h / w, 1];
    const inside = (from, size) => clamp(from, 0, 1 - size);
    return { x: inside(centre[current] - w / 2, w), y: inside(centreY - h / 2, h), w, h };
  }

  function paintVideo(image) {
    const width = screen.clientWidth;
    const height = screen.clientHeight;
    const { videoWidth, videoHeight } = video;
    const p = part();
    c.drawImage(
      image,
      p.x * videoWidth,
      p.y * videoHeight,
      p.w * videoWidth,
      p.h * videoHeight,
      0,
      0,
      width,
      height,
    );
    const X = (x) => ((x - p.x) / p.w) * width;
    const Y = (y) => ((y - p.y) / p.h) * height;
    if (skeleton) {
      c.lineCap = "round";
      for (const halo of [true, false]) {
        c.lineWidth = follow ? (halo ? 6.5 : 4) : halo ? 3.4 : 2;
        for (const [a, b] of BONES) {
          const from = point(current, a);
          const to = point(current, b);
          if (!from || !to) continue;
          c.strokeStyle = halo ? HALO : (a + b) % 2 ? PAPER : a % 2 ? LEFT : RIGHT;
          c.beginPath();
          c.moveTo(X(from[0]), Y(from[1]));
          c.lineTo(X(to[0]), Y(to[1]));
          c.stroke();
        }
      }
    }
    data.contacts.forEach((contact, i) => {
      if (!marked(contact)) return;
      const down = current <= liftOff(contact);
      const x = X(contact.at[0]);
      const y = Y(contact.at[1]);
      if (x < -5 || x > width + 5) return;
      c.fillStyle = COLOUR[contact.leg];
      c.strokeStyle = PAPER;
      c.lineWidth = 1.5;
      c.beginPath();
      c.arc(x, y, follow ? 5 : 3.5, 0, 7);
      c.fill();
      c.stroke();
      const label = down ? `${i + 1} ${NAME[contact.leg]} ${contact.gct}` : `${i + 1}`;
      c.font = `600 16px ${FONT}`;
      c.textAlign = "center";
      c.textBaseline = "middle";
      const box = c.measureText(label).width + 16;
      const middleX = clamp(x, box / 2 + 6, width - box / 2 - 6);
      const top = Math.min(y + (follow ? 14 : 9), height - 32);
      c.fillStyle = INK;
      c.fillRect(middleX - box / 2, top, box, 26);
      c.fillStyle = PAPER;
      c.fillText(label, middleX, top + 14);
    });
  }

  // How the drawing's canvas maps to the video's pixels.
  function drawingView() {
    const width = screen.clientWidth;
    const trackY = screen.clientHeight - 34;
    const scale = (trackY * 0.88) / body.tall;
    const middles = centre.slice(start, end + 1).map((x) => x * body.wide);
    const from = Math.min(...middles) - body.tall * 0.7;
    const to = Math.max(...middles) + body.tall * 0.7;
    const shown = width / scale;
    const camera =
      to - from <= shown
        ? (from + to) / 2
        : clamp(centre[current] * body.wide, from + shown / 2, to - shown / 2);
    return {
      width,
      trackY,
      scale,
      X: (x) => width / 2 + (x - camera) * scale,
      Y: (y) => trackY + (y - body.ground) * scale,
    };
  }

  function paintDrawing() {
    c.fillStyle = PAPER;
    c.fillRect(0, 0, screen.clientWidth, screen.clientHeight);
    if (!body && !measure()) return;
    const view = drawingView();
    c.fillStyle = INK;
    c.fillRect(0, view.trackY, view.width, 2);
    if (data.still) paintPaths(view);

    c.font = `700 16px ${FONT}`;
    c.textAlign = "center";
    c.textBaseline = "alphabetic";
    const size = body.tall * 0.17 * view.scale;
    data.contacts.forEach((contact, i) => {
      if (!marked(contact)) return;
      const x = view.X(contact.at[0] * body.wide);
      c.fillStyle = COLOUR[contact.leg];
      c.fillRect(x - size / 2, view.trackY + 2, size, 7);
      c.fillStyle = INK;
      c.fillText(i + 1, x, view.trackY + 27);
    });
    paintRunner(view);
  }

  // The line that each ankle has left behind.
  function paintPaths(view) {
    c.lineWidth = clamp(view.scale * body.tall * 0.018, 2.5, 5);
    c.lineCap = "butt";
    body.paths.forEach((path, side) => {
      c.strokeStyle = side ? RIGHT : LEFT;
      for (let frame = start + 1; frame <= current; frame++) {
        const a = path[frame - 1];
        const b = path[frame];
        // A jump is a measuring mistake, not a foot.
        if (!a || !b || Math.hypot(b[0] - a[0], b[1] - a[1]) > body.tall * 0.25) continue;
        c.globalAlpha = mix(0.35, 1, (frame - start) / Math.max(1, current - start));
        c.beginPath();
        c.moveTo(view.X(a[0]), view.Y(a[1]));
        c.lineTo(view.X(b[0]), view.Y(b[1]));
        c.stroke();
      }
    });
    c.globalAlpha = 1;
  }

  // The same figure as on the other pages, in the visitor's own positions.
  function paintRunner(view) {
    const m = (view.scale * body.tall) / 1.8; // pixels per metre of runner
    const at = (number) => {
      const p = point(current, number);
      return p && [view.X(p[0] * body.wide), view.Y(p[1] * body.high)];
    };
    const draw = (a, b, sizeA, sizeB) => a && b && limb(c, a, b, sizeA * m, sizeB * m);
    const half = (side) => {
      c.fillStyle = side ? RIGHT : LEFT;
      draw(at(SHOULDER[side]), at(ELBOW[side]), 0.05, 0.038);
      draw(at(ELBOW[side]), at(WRIST[side]), 0.038, 0.028);
      draw(at(HIP[side]), at(KNEE[side]), 0.092, 0.06);
      draw(at(KNEE[side]), at(ANKLE[side]), 0.06, 0.034);
      draw(at(ANKLE[side]), at(HEEL[side]), 0.034, 0.03);
      draw(at(HEEL[side]), at(TOE[side]), 0.034, 0.022);
      draw(at(ANKLE[side]), at(TOE[side]), 0.032, 0.022);
    };
    // The side nearest to the camera goes on top: the right one for a runner
    // moving to the right.
    const near = centre[end] >= centre[start] ? 1 : 0;
    half(1 - near);
    const shoulders = middle(at(SHOULDER[0]), at(SHOULDER[1]));
    const hips = middle(at(HIP[0]), at(HIP[1]));
    if (shoulders && hips) {
      c.fillStyle = INK;
      draw(shoulders, hips, 0.128, 0.1);
      // The head is not measured, so it follows the line of the back.
      const long = Math.hypot(shoulders[0] - hips[0], shoulders[1] - hips[1]) || 1;
      const head = [0, 1].map((k) => shoulders[k] + ((shoulders[k] - hips[k]) / long) * 0.29 * m);
      draw(shoulders, head, 0.052, 0.052);
      c.beginPath();
      c.ellipse(head[0], head[1], 0.098 * m, 0.122 * m, 0, 0, 7);
      c.fill();
    }
    half(near);
  }

  // ---- The timeline and the sentence above it ----

  function report(frame) {
    $(".playhead").style.left = `${clamp((frame - start) / (end - start)) * 100}%`;
    $(".clock").textContent = `${(frame / data.fps).toFixed(2)} s`;
    const i = contactAt(frame);
    const contact = data.contacts[i];
    if (contact) {
      const unused = contact.used ? "" : " (not used in the average)";
      $(".now").textContent =
        `Contact ${i + 1}, ${NAME[contact.leg].toLowerCase()} foot: ${contact.gct}${unused}`;
    } else $(".now").textContent = data.contacts.length ? "In the air" : "";
    for (const mark of timeline.querySelectorAll(".mark"))
      mark.setAttribute("aria-current", Number(mark.dataset.contact) === i);
  }

  function drawTimeline() {
    timeline.querySelectorAll(".mark").forEach((mark) => mark.remove());
    data.contacts.forEach((contact, i) => {
      const mark = document.createElement("button");
      mark.type = "button";
      mark.className = `mark ${contact.leg}${contact.used ? "" : " unused"}`;
      mark.dataset.contact = i;
      mark.textContent = i + 1;
      mark.setAttribute(
        "aria-label",
        `Go to contact ${i + 1}, ${NAME[contact.leg].toLowerCase()} foot, ${contact.gct}`,
      );
      mark.style.left = `${((contact.ic - start) / (end - start)) * 100}%`;
      mark.style.width = `${((liftOff(contact) - contact.ic) / (end - start)) * 100}%`;
      $(`.track.${contact.leg}`).append(mark);
    });
    const any = data.contacts.length > 0;
    for (const part of root.querySelectorAll(".with-contacts")) part.hidden = !any;
    for (const part of root.querySelectorAll(".without-contacts")) part.hidden = any;
  }

  // ---- Moving through the clip ----

  // One jump at a time: while one is under way only the newest target is kept.
  function seek(frame) {
    if (!ready) return;
    frame = clamp(frame, start, end);
    report(frame);
    const busy = target !== null;
    target = frame;
    if (!busy) go();
  }
  // The middle of the frame, so that rounding cannot land on its neighbour.
  const go = () => (video.currentTime = (target + 0.5) / data.fps);

  video.addEventListener("seeked", () => {
    if (target === null) return;
    const last = video.duration * data.fps - 1;
    const at = Math.floor(video.currentTime * data.fps + 0.01);
    if (at !== target && target <= last) return go();
    const frame = target;
    target = null;
    paint(frame / data.fps);
  });

  function toggle() {
    if (!ready) return;
    if (video.paused) video.play().catch(() => {});
    else video.pause();
  }
  function jump(i) {
    video.pause();
    seek(landing(data.contacts[i]));
  }
  function step(direction) {
    const from = target ?? current;
    const places = data.contacts.map(landing);
    const i =
      direction > 0
        ? places.findIndex((place) => place > from)
        : places.findLastIndex((place) => place < from);
    jump(i >= 0 ? i : direction > 0 ? 0 : places.length - 1);
  }

  // ---- Controls ----

  // A group of buttons of which one is pressed.
  function choice(selector, choose) {
    const buttons = [...root.querySelectorAll(`${selector} button`)];
    for (const button of buttons) {
      button.addEventListener("click", () => {
        for (const other of buttons) other.setAttribute("aria-pressed", other === button);
        choose(button.value);
      });
    }
  }
  const redraw = () => paint((current + 0.5) / data.fps);
  const setSpeed = (speed) => {
    video.playbackRate = speed;
    video.defaultPlaybackRate = speed;
  };

  $(".play").addEventListener("click", toggle);
  $(".previous").addEventListener("click", () => step(-1));
  $(".following").addEventListener("click", () => step(1));
  choice(".modes", (value) => {
    mode = value;
    root.classList.toggle("is-video", mode === "video");
    fit();
  });
  choice(".speeds", (value) => setSpeed(Number(value)));
  $(".follow").addEventListener("click", (event) => {
    follow = !follow;
    event.currentTarget.setAttribute("aria-pressed", follow);
    redraw();
  });
  $(".skeleton").addEventListener("click", (event) => {
    skeleton = !skeleton;
    event.currentTarget.setAttribute("aria-pressed", skeleton);
    redraw();
  });
  canvas.addEventListener("click", toggle);
  canvas.addEventListener("keydown", (event) => {
    const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (direction) {
      video.pause();
      seek((target ?? current) + direction);
    } else if (event.key === " ") toggle();
    else return;
    event.preventDefault();
  });

  const frameUnder = (event) => {
    const box = $(".track.L").getBoundingClientRect();
    return Math.round(start + ((event.clientX - box.left) / box.width) * (end - start));
  };
  timeline.addEventListener("pointerdown", (event) => {
    if (!ready || event.target.closest(".mark")) return;
    dragging = true;
    timeline.setPointerCapture(event.pointerId);
    video.pause();
    seek(frameUnder(event));
  });
  timeline.addEventListener("pointermove", (event) => dragging && seek(frameUnder(event)));
  for (const name of ["pointerup", "pointercancel"])
    timeline.addEventListener(name, () => (dragging = false));
  timeline.addEventListener("click", (event) => {
    const mark = event.target.closest(".mark");
    if (mark && ready) jump(Number(mark.dataset.contact));
  });

  // ---- The video ----

  video.addEventListener("play", () => ($(".play").textContent = "Pause"));
  video.addEventListener("pause", () => ($(".play").textContent = "Play"));
  video.addEventListener("ended", () => {
    seek(start);
    video.play().catch(() => {});
  });
  video.addEventListener("error", () => say("This browser could not play the clip."));
  if ("requestVideoFrameCallback" in video) {
    const tick = (_now, frame) => {
      if (target === null) paint(frame.mediaTime);
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  } else {
    const tick = () => {
      if (!video.paused && target === null)
        paint(Math.floor(video.currentTime * data.fps + 0.01) / data.fps);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function fit() {
    const density = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.round(screen.clientWidth * density);
    canvas.height = Math.round(screen.clientHeight * density);
    redraw();
  }

  video.addEventListener(
    "loadedmetadata",
    async () => {
      // An iPhone decodes nothing until the first play, so start and stop.
      await video.play().catch(() => {}); // the Play button still works
      video.pause();
      ready = true;
      say("");
      setSpeed(START_SPEED);
      new ResizeObserver(fit).observe(screen);
      const used = data.contacts.filter((one) => one.used);
      const contact = used[2] ?? used[0] ?? data.contacts[0];
      seek(contact ? landing(contact) : Math.round(mix(start, end, 0.6)));
    },
    { once: true },
  );

  // Shows new data, such as the contacts once they are known, without moving.
  function update(next) {
    data = next;
    study();
    body = null;
    drawTimeline();
    if (ready) redraw();
  }

  update(first);
  video.src = address;
  video.load();
  return { update, jump, pause: () => video.pause() };
}
