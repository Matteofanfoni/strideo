/* Contact player: the analysed clip with the skeleton and the ground contacts
   drawn over it in the browser. The payload is built by contact_player.py.

   Each video frame and its overlay are painted onto one canvas together, and
   the overlay is picked from the timestamp of the frame being painted, so the
   two always match. The <video> underneath only decodes. */

const NAME = { L: 'Left', R: 'Right' };
const RATES = [[1, 'Normal'], [0.5, '1/2'], [0.25, '1/4'], [0.1, '1/10']];
// MediaPipe landmark numbers.
const BONES = [
  [11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [27, 29], [27, 31], [29, 31],
  [24, 26], [26, 28], [28, 30], [28, 32], [30, 32],
];
const FEET = [[31, 29], [32, 30]]; // [toe, heel], left then right
const FOLLOW_H = 0.4; // share of the frame's height shown when following

function create(root) {
  const $ = (sel) => root.querySelector(sel);
  const video = $('video'), canvas = $('canvas'), stage = $('.stage'), lanes = $('.lanes');
  const g = canvas.getContext('2d');
  const colours = getComputedStyle(root);
  const col = (name) => colours.getPropertyValue(name).trim();
  const LEFT = col('--accent'), RIGHT = col('--brand'), NAVY = col('--navy');

  let data = null, url = null;
  let start = 0, end = 1, cur = 0, want = null, slow = 0;
  let ready = false, dragging = false, gone = false, follow = true, skeleton = true;
  let centre = [], centreY = 0.5;

  const point = (f, i) => {
    const at = data.points.indexOf(i), row = data.frames[f];
    return row && row[at] ? row[at] : null;
  };
  const say = (text) => { $('.msg').hidden = !text; $('.msg').textContent = text || ''; };
  const toeOff = (c) => (c.to === null ? c.ic + 1 : c.to);
  const landing = (c) => Math.min(end, Math.ceil(c.ic));
  const activeAt = (f) => data.contacts.findIndex((c) => c.ic <= f && f <= toeOff(c));

  // ── What the payload implies ──
  function prepare() {
    const n = data.frames.length;
    const [lo, hi] = data.window || [0, n - 1];
    start = Math.max(0, Math.round(lo) - 4);
    end = Math.min(n - 1, Math.round(Math.max(hi, ...data.contacts.map(toeOff))) + 4);

    const hips = data.frames.map((_, f) => {
      const a = point(f, 23), b = point(f, 24);
      return a && b ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : null;
    });
    const pts = hips.map((h, f) => h && [f, h[0]]).filter(Boolean);
    if (pts.length > 1) {
      // A straight line plus the smoothed remainder, so the view neither
      // shakes with the pose nor lags behind the runner.
      const mean = (k) => pts.reduce((s, p) => s + p[k], 0) / pts.length;
      const mf = mean(0), mx = mean(1);
      const slope = pts.reduce((s, p) => s + (p[0] - mf) * (p[1] - mx), 0)
        / pts.reduce((s, p) => s + (p[0] - mf) ** 2, 0);
      centre = data.frames.map((_, f) => {
        let sum = 0, weight = 0;
        for (const [pf, px] of pts) {
          const k = Math.exp(-((pf - f) ** 2) / 288);
          sum += k * (px - mx - slope * (pf - mf));
          weight += k;
        }
        return mx + slope * (f - mf) + (weight > 1e-6 ? sum / weight : 0);
      });
      const ys = hips.filter(Boolean).map((h) => h[1]).sort((a, b) => a - b);
      centreY = ys[ys.length >> 1];
    } else {
      centre = data.frames.map(() => 0.5);
      centreY = 0.5;
    }

    // Where each contact landed: the toe (the heel, for a heel strike) on the
    // first frame it is down. One foot is on the ground then, so take the
    // lower one: the pose model sometimes swaps left and right, and the named
    // leg would be the one in the air. A contact the averages leave out gets
    // no mark, since its position is not reliable.
    for (const c of data.contacts) {
      const f = landing(c);
      const feet = FEET.filter(([toe, heel]) => point(f, toe) && point(f, heel));
      const low = ([toe, heel]) => Math.max(point(f, toe)[1], point(f, heel)[1]);
      const foot = feet.sort((a, b) => low(b) - low(a))[0];
      c.at = foot && c.used
        ? [point(f, foot[c.strike === 'heel' ? 1 : 0])[0], low(foot)]
        : null;
    }
  }

  // ── Drawing ──
  function view() {
    if (!video.videoWidth) return { x: 0, y: 0, w: 1, h: 1 };
    // How much wider the stage is than the clip, for equal heights.
    const wider = canvas.width / canvas.height / (video.videoWidth / video.videoHeight);
    let h = follow ? FOLLOW_H : 1, w = h * wider;
    if (w > 1) { h /= w; w = 1; }
    const clamp = (v, size) => Math.min(1 - size, Math.max(0, v));
    return { x: clamp(centre[cur] - w / 2, w), y: clamp(centreY - h / 2, h), w, h };
  }

  // A contact's mark shows while its foot is down, and afterwards too when
  // the camera is known to be still; otherwise it would slide off its spot.
  const marked = (c) => c.at && cur >= c.ic && (data.still || cur <= toeOff(c));

  // Paint the frame the video is on. `hint` is the browser's own idea of its
  // time, which can be one frame older than the picture; the frame's own
  // timestamp is used wherever the browser gives it.
  function paint(hint) {
    if (!ready || gone || !video.videoWidth) return;
    try { paintFrame(hint); } catch (e) { giveUp(e); }
  }
  function giveUp(error) {
    if (gone) return;
    gone = true;
    document.removeEventListener('click', onRow);
    clearTimeout(slow);
    console.error('Contact player:', error);
    playPlain(root);
  }
  function paintFrame(hint) {
    let image = video, t = hint, frame = null;
    if (window.VideoFrame) {
      try {
        frame = new VideoFrame(video);
        const own = frame.timestamp / 1e6;
        if (Math.abs(own - hint) < 0.1) { image = frame; t = own; }
      } catch (e) { /* keep the hint */ }
    }
    cur = Math.max(0, Math.min(data.frames.length - 1, Math.round(t * data.fps)));

    const W = canvas.width, H = canvas.height, s = view();
    const u = W / stage.clientWidth;
    const VW = video.videoWidth, VH = video.videoHeight;
    g.drawImage(image, s.x * VW, s.y * VH, s.w * VW, s.h * VH, 0, 0, W, H);
    if (frame) frame.close();

    const X = (x) => ((x - s.x) / s.w) * W, Y = (y) => ((y - s.y) / s.h) * H;
    g.lineCap = 'round';
    if (skeleton) {
      for (const halo of [true, false]) {
        for (const [a, b] of BONES) {
          const p = point(cur, a), q = point(cur, b);
          if (!p || !q) continue;
          const side = a % 2 && b % 2 ? '#6E9BF0' : a % 2 || b % 2 ? '#F3F5F8' : '#5FC4B5';
          g.beginPath();
          g.moveTo(X(p[0]), Y(p[1]));
          g.lineTo(X(q[0]), Y(q[1]));
          g.lineWidth = (follow ? (halo ? 6 : 3.4) : halo ? 3.4 : 2) * u;
          g.strokeStyle = halo ? 'rgba(11,20,35,.55)' : side;
          g.stroke();
        }
      }
    }

    g.textAlign = 'center';
    g.textBaseline = 'middle';
    const r = (follow ? 4.5 : 3.2) * u, drop = (follow ? 20 : 13) * u;
    data.contacts.forEach((c, i) => {
      if (!marked(c)) return;
      const on = cur <= toeOff(c), x = X(c.at[0]), y = Y(c.at[1]);
      if (x < -r || x > W + r) return;
      g.strokeStyle = '#fff';
      g.lineWidth = 1.5 * u;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x, y + drop); g.stroke();
      g.beginPath(); g.arc(x, y, r, 0, 7);
      g.fillStyle = c.leg === 'L' ? LEFT : RIGHT;
      g.fill(); g.stroke();
      const label = on ? `${i + 1} ${NAME[c.leg]} ${c.gct}` : `${i + 1}`;
      g.font = `600 ${(on ? 15 : 13) * u}px Inter, sans-serif`;
      const w = g.measureText(label).width + 14 * u, h = (on ? 26 : 21) * u;
      const lx = Math.min(W - w / 2 - 6 * u, Math.max(w / 2 + 6 * u, x));
      const ly = y + drop + h / 2;
      g.fillStyle = NAVY;
      g.beginPath(); g.roundRect(lx - w / 2, ly - h / 2, w, h, 6 * u); g.fill();
      g.fillStyle = '#F3F5F8';
      g.fillText(label, lx, ly + u);
    });

    if (want === null) report(cur);
    if (!video.paused && cur >= end) seek(start);
  }

  // The timeline, the caption and the page's contact table.
  function report(f) {
    $('.head').style.left = `${Math.min(100, Math.max(0, ((f - start) / (end - start)) * 100))}%`;
    $('.clock').textContent = `${(f / data.fps).toFixed(2)} s`;
    const i = activeAt(f), c = data.contacts[i];
    $('.what').textContent = c
      ? `Contact ${i + 1}, ${NAME[c.leg].toLowerCase()} foot, ${c.gct}${c.used ? '' : ', not used in averages'}`
      : data.note;
    const on = (el) => el.classList.toggle('on', Number(el.dataset.contact) === i);
    root.querySelectorAll('.c').forEach(on);
    document.querySelectorAll('tr[data-contact]').forEach(on);
  }

  // ── Moving through the clip ──
  // One seek at a time: while one is running only the newest target is kept.
  function seek(f) {
    if (!ready) return;
    f = Math.max(start, Math.min(end, f));
    report(f);
    const busy = want !== null;
    want = f;
    if (!busy) go();
  }
  // The middle of the frame, so rounding cannot land on its neighbour.
  function go() {
    video.currentTime = (want + 0.5) / data.fps;
    // Only a jump to a part that has not arrived yet takes long enough to say.
    clearTimeout(slow);
    slow = setTimeout(() => { $('.wait').hidden = false; }, 400);
  }
  function onSeeked() {
    if (want === null) return;
    const last = video.duration * data.fps - 1;
    const at = Math.floor(video.currentTime * data.fps + 0.01);
    if (at !== want && want <= last) { go(); return; }
    const f = want;
    want = null;
    clearTimeout(slow);
    $('.wait').hidden = true;
    say('');
    paint(f / data.fps);
  }
  const toggle = () => {
    if (!ready) return;
    if (video.paused) video.play().catch(() => {}); else video.pause();
  };
  const jump = (i) => { video.pause(); seek(landing(data.contacts[i])); };
  const step = (dir) => {
    const f = want ?? cur, at = data.contacts.map(landing);
    let i = dir > 0 ? at.findIndex((x) => x > f) : at.findLastIndex((x) => x < f);
    if (i < 0) i = dir > 0 ? 0 : at.length - 1;
    jump(i);
  };

  // ── Controls ──
  $('.play').onclick = toggle;
  $('.prev').onclick = () => step(-1);
  $('.next').onclick = () => step(1);
  $('.follow-btn').onclick = (e) => {
    follow = !follow;
    e.currentTarget.setAttribute('aria-pressed', follow);
    stage.classList.toggle('follow', follow);
    size();
  };
  $('.skel').onclick = (e) => {
    skeleton = !skeleton;
    e.currentTarget.setAttribute('aria-pressed', skeleton);
    paint(cur / data.fps);
  };
  const rate = (r) => {
    video.playbackRate = video.defaultPlaybackRate = r;
    for (const b of $('.speeds').children) b.setAttribute('aria-pressed', Number(b.dataset.r) === r);
  };
  for (const [r, text] of RATES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.r = r;
    b.textContent = text;
    b.onclick = () => rate(r);
    $('.speeds').append(b);
  }
  canvas.onclick = (e) => {
    if (!ready) return;
    const box = canvas.getBoundingClientRect(), s = view();
    const i = data.contacts.findIndex((c) => {
      if (!marked(c)) return false;
      const x = ((c.at[0] - s.x) / s.w) * box.width, y = ((c.at[1] - s.y) / s.h) * box.height;
      return Math.abs(x - (e.clientX - box.left)) < 24 && Math.abs(y + 14 - (e.clientY - box.top)) < 28;
    });
    if (i >= 0) jump(i); else toggle();
  };
  canvas.onkeydown = (e) => {
    const dir = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (dir) { e.preventDefault(); video.pause(); seek((want ?? cur) + dir); }
    else if (e.key === ' ') { e.preventDefault(); toggle(); }
  };
  const frameAt = (e) => {
    const box = lanes.getBoundingClientRect();
    return Math.round(start + ((e.clientX - box.left) / box.width) * (end - start));
  };
  lanes.onpointerdown = (e) => {
    if (!ready || e.target.closest('.c')) return;
    dragging = true;
    lanes.setPointerCapture(e.pointerId);
    video.pause();
    seek(frameAt(e));
  };
  lanes.onpointermove = (e) => { if (dragging) seek(frameAt(e)); };
  lanes.onpointerup = lanes.onpointercancel = () => { dragging = false; };
  lanes.onclick = (e) => {
    const c = e.target.closest('.c');
    if (c && ready) jump(Number(c.dataset.contact));
  };
  // The contact table is further down the page, outside this component: a
  // click on one of its rows brings the player into view, at that contact.
  function onRow(e) {
    const row = e.target.closest && e.target.closest('tr[data-contact]');
    if (!row || !ready || !data.contacts[Number(row.dataset.contact)]) return;
    jump(Number(row.dataset.contact));
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    root.scrollIntoView({ block: 'center', behavior: still ? 'auto' : 'smooth' });
  }
  document.addEventListener('click', onRow);

  // ── Video events ──
  video.addEventListener('seeked', onSeeked);
  video.addEventListener('play', () => { $('.play').textContent = 'Pause'; });
  video.addEventListener('pause', () => { $('.play').textContent = 'Play'; });
  video.addEventListener('ended', () => { seek(start); video.play().catch(() => {}); });
  video.addEventListener('error', () => { if (video.src) say('This browser could not play the clip.'); });
  if ('requestVideoFrameCallback' in video) {
    const tick = (_, meta) => {
      if (gone) return;
      if (want === null) paint(meta.mediaTime);
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  } else {
    const tick = () => {
      if (gone) return;
      if (!video.paused && want === null) {
        paint(Math.floor(video.currentTime * data.fps + 0.01) / data.fps);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function size() {
    const d = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(stage.clientWidth * d), h = Math.round(stage.clientHeight * d);
    if (!w || !h) return;
    canvas.width = w;
    canvas.height = h;
    if (data) paint(cur / data.fps);
  }
  const observer = new ResizeObserver(size);
  observer.observe(stage);

  // Streamed, not fetched whole first: on a slow connection the clip would
  // take many seconds to arrive, and the first frame needs little of it. The
  // browser goes on to buffer the rest while the visitor looks.
  function load() {
    ready = false;
    want = null;
    say('Loading the video');
    video.addEventListener('loadedmetadata', async () => {
      // An iPhone decodes nothing until the first play, so start and stop.
      try { await video.play(); } catch (e) { /* the Play button still works */ }
      video.pause();
      if (gone) return;
      ready = true;
      // The message goes with the first frame drawn (onSeeked), or after a
      // while regardless, so it can never cover a player that works.
      setTimeout(() => { if (!gone && want === null) say(''); }, 5000);
      size();
      rate(0.25);
      const first = data.contacts.find((c) => c.used);
      seek(first ? landing(first) : Math.round((start + end) / 2));
    }, { once: true });
    video.src = url;
    video.load();
  }

  function drawLanes() {
    root.querySelectorAll('.c').forEach((el) => el.remove());
    const span = end - start;
    data.contacts.forEach((c, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `c ${c.leg}${c.used ? '' : ' no'}`;
      b.dataset.contact = i;
      b.setAttribute('aria-label', `Go to contact ${i + 1}, ${NAME[c.leg].toLowerCase()} foot, ${c.gct}`);
      b.style.left = `${((c.ic - start) / span) * 100}%`;
      b.style.width = `${((toeOff(c) - c.ic) / span) * 100}%`;
      const label = document.createElement('i');
      label.textContent = i + 1;
      b.append(label);
      $(c.leg === 'L' ? '.lane-l' : '.lane-r').append(b);
    });
    const any = data.contacts.length > 0;
    $('.prev').hidden = $('.next').hidden = !any;
  }

  return {
    update(next) {
      if (gone) return;
      const text = JSON.stringify(next);
      if (text === this.last) return;
      this.last = text;
      data = JSON.parse(text);
      prepare();
      drawLanes();
      if (data.url !== url) { url = data.url; load(); }
      else if (ready) paint(cur / data.fps);
    },
    destroy() {
      gone = true;
      document.removeEventListener('click', onRow);
      observer.disconnect();
      video.pause();
      video.removeAttribute('src');
    },
  };
}

/* The backup when the player cannot run: the clip on its own, with the
   browser's own controls. */
function playPlain(root, url) {
  const video = root.querySelector('video');
  for (const part of ['canvas', '.msg', '.wait', '.time', '.bar']) root.querySelector(part).hidden = true;
  root.querySelector('.stage').classList.remove('follow');
  video.classList.add('plain');
  video.controls = true;
  video.playbackRate = video.defaultPlaybackRate = 1;
  video.removeAttribute('aria-hidden');
  video.removeAttribute('tabindex');
  if (url) { video.src = url; video.load(); }
}

export default function (component) {
  const root = component.parentElement.querySelector('.cp');
  // Streamlit calls this again whenever the page reruns. One player lives on
  // across those calls, so a rerun never interrupts what is playing.
  if (root.plain) return undefined;
  try {
    if (!root.contactPlayer) root.contactPlayer = create(root);
    root.contactPlayer.update(component.data);
  } catch (e) {
    console.error('Contact player:', e);
    root.plain = true;
    if (root.contactPlayer) root.contactPlayer.destroy();
    playPlain(root, component.data.url);
    return undefined;
  }
  return () => setTimeout(() => {
    if (root.isConnected || !root.contactPlayer) return;
    root.contactPlayer.destroy();
    root.contactPlayer = null;
  });
}
