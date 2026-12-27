// The Results page: this visitor's results, or the empty page.
import { createPlayer } from "./player.js";
import { drawCrossing, reveal, still } from "./site.js";
import { ask, askFile, askPage, hasVisit } from "./visit.js";

const results = document.getElementById("results");
const emptyLane = document.getElementById("empty-lane");
new ResizeObserver(() => drawCrossing(emptyLane, 0.55, false)).observe(emptyLane);

const players = {}; // by lane
const all = (selector) => [...results.querySelectorAll(selector)];
const runOf = (element) => element.closest("[data-run]");

// What went wrong is said at the top of the clip it happened to.
function tell(run, problem) {
  run.querySelector("[data-problem]").textContent = problem.message;
}

// ---- One clip at a time ----

async function open(lane) {
  for (const run of all("[data-run]")) run.hidden = run.dataset.run !== lane;
  for (const tab of all("[data-tab]")) tab.setAttribute("aria-pressed", tab.dataset.tab === lane);
  for (const player of Object.values(players)) player?.pause();
  const run = results.querySelector(`[data-run="${lane}"]`);
  const place = run.querySelector("[data-player]");
  if (!still) ScrollTrigger.refresh();
  if (!place || lane in players) return;
  players[lane] = null; // on its way
  const message = place.querySelector(".message");
  try {
    const [video, data] = await Promise.all([
      askFile(`/results/${lane}/video`, null, (share) => {
        message.textContent = `Loading the video: ${Math.floor(share * 10) * 10}%`;
      }),
      ask("GET", `/results/${lane}/player`),
    ]);
    // Kept in the page's memory, so every jump is instant.
    players[lane] = createPlayer(place, URL.createObjectURL(video), data);
  } catch (problem) {
    delete players[lane];
    message.textContent = "We could not load the video.";
    if (problem.status === undefined) throw problem;
  }
}

// ---- Saving ----

let opened = null; // the results file on show, when it is not this visit's

const SAVE = {
  video: {
    name: (clip) => `strideo-${clip}.mp4`,
    busy: "Making the video",
    get: (clip) => askFile(`/results/${clip}/video?drawn=1`),
  },
  report: {
    name: () => "strideo-results.pdf",
    busy: "Making the PDF",
    get: () => (opened ? askFile("/results/open/report", opened) : askFile("/results/report")),
  },
  file: {
    name: () => `strideo-results-${new Date().toISOString().slice(0, 10)}.json`,
    busy: "Making the file",
    get: () => askFile("/results/file"),
  },
};

async function save(button) {
  const { name, busy, get } = SAVE[button.dataset.save];
  const label = button.textContent;
  const said = button.closest(".stack").querySelector("[data-problem]");
  said.textContent = "";
  button.disabled = true;
  button.textContent = busy;
  try {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await get(button.dataset.clip));
    link.download = name(button.dataset.clip);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
  } catch (problem) {
    said.textContent = problem.message;
    if (problem.status === undefined) throw problem;
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
}

// ---- The second method ----

// Renews the parts of the page that depend on it, and nothing else: what is
// playing or open stays as it is.
async function renew() {
  const fresh = document.createElement("template");
  fresh.innerHTML = await askPage("/results/content");
  for (const part of all("[data-live]")) {
    const next = fresh.content.querySelector(`[data-live="${part.dataset.live}"]`);
    if (next) part.replaceWith(next);
  }
  for (const [lane, player] of Object.entries(players))
    player?.update(await ask("GET", `/results/${lane}/player`));
  if (!still) ScrollTrigger.refresh();
}

async function look() {
  const now = await ask("GET", "/results/second");
  let changed = false;
  for (const [lane, { state, stage, share }] of Object.entries(now)) {
    const part = results.querySelector(`[data-live="second-${lane}"]`);
    if (state !== part.dataset.state) changed = true;
    else if (state === "running" && stage) {
      part.querySelector(".stage").textContent = stage;
      part.querySelector(".meter i").style.width = `${share * 100}%`;
    }
  }
  if (changed) await renew();
}

let watching = false;
async function watch() {
  if (watching) return;
  watching = true;
  try {
    while (all('[data-state="running"]').length) {
      await new Promise((resolve) => setTimeout(resolve, 2000));
      try {
        await look();
      } catch (problem) {
        if (problem.status !== 0) throw problem; // 0: no connection, so ask again
      }
    }
  } finally {
    watching = false;
  }
}

async function runSecond(button) {
  button.disabled = true;
  try {
    await ask("POST", `/results/${button.dataset.second}/second`);
    await renew();
    await watch();
  } catch (problem) {
    button.disabled = false;
    tell(runOf(button), problem);
    if (problem.status === undefined) throw problem;
  }
}

// ---- The page ----

results.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  const { tab, save: toSave, second, go } = button.dataset;
  if (tab) open(tab);
  else if (toSave) save(button);
  else if (second) runSecond(button);
  else if (go) {
    const run = runOf(button);
    players[run.dataset.run]?.jump(Number(go));
    run
      .querySelector("[data-player]")
      ?.scrollIntoView({ block: "center", behavior: still ? "auto" : "smooth" });
  }
});

function show(page) {
  results.innerHTML = page;
  document.querySelector(".next h2").textContent = "Got another clip?";
  reveal(results);
  open(results.querySelector("[data-run]").dataset.run);
}

const openFile = document.getElementById("open-file");
const savedFile = document.getElementById("saved-file");
document.getElementById("open-note").hidden = false;
openFile.hidden = false; // it needs this script, so the page starts without it
openFile.addEventListener("click", () => savedFile.click());
savedFile.addEventListener("change", async () => {
  const [file] = savedFile.files;
  savedFile.value = ""; // so that the same file can be chosen again
  if (!file) return;
  openFile.disabled = true;
  try {
    const page = await askPage("/results/open", file);
    opened = file;
    show(page);
    scrollTo(0, 0);
  } catch (problem) {
    document.getElementById("open-problem").textContent = problem.message;
    if (problem.status === undefined) throw problem;
  } finally {
    openFile.disabled = false;
  }
});

if (hasVisit()) {
  try {
    show(await askPage("/results/content"));
    await watch();
  } catch (problem) {
    // 404: nothing analysed yet. 410: deleted after an hour. The empty page
    // is right for both.
    if (problem.status !== 404 && !problem.over) throw problem;
  }
}
