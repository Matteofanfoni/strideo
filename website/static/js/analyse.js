// The Analyse page: agreeing, adding clips to lanes, and waiting for the result.
import { drawCrossing, still } from "./site.js";
import { drawRunner, makeView, prepare } from "./runner.js";
import { campaign, mark, withCampaign } from "./analytics.js";
import { ask, begin, finish, hasVisit, upload } from "./visit.js";

const agreed = document.getElementById("agreed");
const agreeProblem = document.getElementById("agree-problem");
const form = document.getElementById("runner");
const go = document.getElementById("go");
const missing = document.getElementById("missing");
const MAX_BYTES = 500 * 1024 * 1024;
const RUNNING_SPEED = { threshold: 2.4, "1500m": 3, "800m": 3.6 }; // metres a second, for the drawing

// ---- The lanes ----

const lanes = [...document.querySelectorAll(".lane")].map((element) => ({
  element,
  key: element.dataset.lane,
  name: element.dataset.name,
  said: element.querySelector(".said"),
  notes: element.querySelector(".notes"),
  shoes: element.querySelector(".shoes"),
  shoe: element.querySelector("select"),
  file: element.querySelector("input[type=file]"),
  button: element.querySelector("button"),
  runner: element.querySelector("canvas"),
  clip: null, // what the server says about it: name, notes, checking
  problem: "",
  sending: false,
}));

function showLane(lane) {
  const { clip, problem, sending } = lane;
  lane.element.classList.toggle("filled", Boolean(clip));
  lane.element.classList.toggle("wrong", Boolean(problem));
  if (!sending) lane.said.textContent = problem || clip?.name || "No clip yet";
  lane.shoes.hidden = !clip;
  const notes = clip ? [...clip.notes] : [];
  if (clip?.checking) notes.push("Checking the runner's size in the picture and the camera.");
  lane.notes.replaceChildren(
    ...notes.map((note) => Object.assign(document.createElement("li"), { textContent: note })),
  );
  lane.button.textContent = clip ? "Remove" : "Upload clip";
  lane.button.className = clip ? "btn line" : "btn";
  lane.button.disabled = sending;
  lane.button.setAttribute(
    "aria-label",
    clip ? `Remove the ${lane.name} clip` : `Upload clip for ${lane.name}`,
  );
  if (clip) drawLaneRunner(lane, 1.1);
}

function drawLaneRunner(lane, x) {
  const [c, width, height] = prepare(lane.runner);
  if (width) drawRunner(c, x, makeView((height * 0.9) / 1.84, x, width * 0.52, height - 1));
}

function show() {
  lanes.forEach(showLane);
  const filled = lanes.filter((lane) => lane.clip);
  const bare = filled.find((lane) => !lane.shoe.value);
  go.textContent = filled.length > 1 ? `Analyse ${filled.length} clips` : "Analyse 1 clip";
  let need = "";
  if (!agreed.checked) need = "Tick the box at the top to agree.";
  else if (lanes.some((lane) => lane.sending)) need = "Wait until your clip has arrived.";
  else if (!filled.length) need = "Add a clip to at least one lane.";
  else if (bare) need = `Choose the shoes for the ${bare.name} clip.`;
  else if (!form.height_cm.value) need = "Enter the runner's height.";
  else if (!form.height_cm.checkValidity())
    need = `Enter a height from ${form.height_cm.min} to ${form.height_cm.max} cm.`;
  go.disabled = Boolean(need);
  missing.textContent = need;
}

// Takes the server's word for which clips there are.
function accept(state) {
  for (const lane of lanes) lane.clip = state.clips[lane.key] ?? null;
  show();
  if (lanes.some((lane) => lane.clip?.checking)) lookAgain();
}

let looking;
function lookAgain() {
  clearTimeout(looking);
  looking = setTimeout(() => ask("GET", "/analyse/visit").then(accept).catch(fail), 1500);
}

// ---- When something goes wrong ----

function fail(problem) {
  if (!(problem instanceof Error) || problem.status === undefined) throw problem;
  if (problem.over) {
    agreed.checked = false;
    for (const lane of lanes) lane.clip = null;
  }
  agreeProblem.textContent = problem.message;
  show();
  if (problem.over) agreed.focus();
}

// ---- Agreeing ----

// One change at a time: a new visit must not start while the last one ends.
let changes = Promise.resolve();
const agreementChanged = () => (changes = changes.then(followBox));

agreed.addEventListener("change", agreementChanged);

async function followBox() {
  if (agreed.checked === hasVisit()) return;
  agreeProblem.textContent = "";
  agreed.disabled = true;
  try {
    if (agreed.checked) await begin();
    else {
      const had = lanes.some((lane) => lane.clip);
      await finish();
      for (const lane of lanes) lane.clip = null;
      if (had) agreeProblem.textContent = "Your clips have been deleted.";
    }
  } catch (problem) {
    agreed.checked = hasVisit(); // the clips are still there if this failed
    fail(problem);
  } finally {
    agreed.disabled = false;
  }
  show();
}

// A clip was added before agreeing, so ask there and then. Agreeing ticks the
// box and carries on: with the file that was dropped, or by choosing one.
const question = document.getElementById("ask");
const yes = document.getElementById("ask-yes");
let agreedTo = () => {};

function askToAgree(lane, file) {
  yes.textContent = file ? "I agree, upload the clip" : "I agree, choose a clip";
  agreedTo = () => (file ? addClip(lane, file) : lane.file.click());
  question.showModal();
}

yes.addEventListener("click", () => {
  agreed.checked = true;
  agreementChanged();
  agreedTo(); // within the click, or the browser refuses to open the file window
});

// ---- Adding and removing clips ----

async function addClip(lane, file) {
  if (!file || lane.sending) return;
  if (!agreed.checked) return askToAgree(lane, file);
  await changes;
  if (!hasVisit()) return agreeProblem.scrollIntoView({ block: "center" }); // says why
  lane.problem = "";
  if (file.size > MAX_BYTES) {
    lane.problem = "That clip is over 500 MB. Trim it to 5 seconds or less.";
    return show();
  }
  lane.sending = true;
  mark("upload_started");
  show();
  try {
    const state = await upload(lane.key, file, (share) => {
      lane.said.textContent =
        share < 1 ? `Uploading, ${Math.round(share * 100)}%` : "Looking at the clip";
    });
    lane.sending = false;
    accept(state);
  } catch (problem) {
    lane.sending = false;
    if (problem.over) fail(problem);
    else lane.problem = problem.message;
    show();
  }
}

for (const lane of lanes) {
  lane.button.addEventListener("click", async () => {
    lane.problem = "";
    if (lane.clip) {
      await ask("DELETE", `/analyse/clips/${lane.key}`).then(accept).catch(fail);
    } else if (agreed.checked) lane.file.click();
    else askToAgree(lane);
  });
  lane.file.addEventListener("change", () => {
    addClip(lane, lane.file.files[0]);
    lane.file.value = "";
  });
  lane.shoe.addEventListener("change", show);
  lane.element.addEventListener("dragover", (event) => {
    event.preventDefault();
    lane.element.classList.add("over");
  });
  lane.element.addEventListener("dragleave", () => lane.element.classList.remove("over"));
  lane.element.addEventListener("drop", (event) => {
    event.preventDefault();
    lane.element.classList.remove("over");
    addClip(lane, event.dataTransfer.files[0]);
  });
}

// ---- About the runner ----

const typed = () => Object.fromEntries(new FormData(form));
const aims = document.getElementById("aims");

async function suggestPaces() {
  // Only what the paces need: this can happen before the visitor has agreed.
  const bests = Object.fromEntries(
    Object.entries(typed()).filter(([name]) => /_(event|pb)$/.test(name)),
  );
  const { paces, problems } = await ask("POST", "/analyse/paces", bests);
  for (const lane of lanes) {
    lane.element.querySelector(".aim").textContent = paces ? `Aim for ${paces[lane.key]}` : "";
  }
  const source =
    "The pace beside each lane is worked out from your personal bests. Use it when you film.";
  aims.textContent = [...problems, paces ? source : ""].join(" ").trim();
}
form.addEventListener("input", show);
form.addEventListener("change", (event) => {
  if (/_(event|pb)$/.test(event.target.name)) suggestPaces().catch(fail);
});

// ---- Analysing ----

const wait = document.getElementById("wait");
const waitRunner = document.getElementById("wait-runner");
wait.addEventListener("cancel", (event) => event.preventDefault()); // the Escape key

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function watch() {
  if (!wait.open) wait.showModal();
  let shown = 0;
  let real = 0;
  const draw = () => {
    // Moves smoothly between the server's reports.
    shown += (real - shown) * 0.04;
    drawCrossing(waitRunner, still ? 0.5 : shown, false);
  };
  if (still) draw();
  else gsap.ticker.add(draw);
  try {
    for (let missed = 0; ; await pause(800)) {
      let now;
      try {
        now = await ask("GET", "/analyse/progress");
        missed = 0;
      } catch (problem) {
        // A short break in the connection does not stop the analysis.
        if (problem.over || ++missed > 20) throw problem;
        continue;
      }
      real = now.share;
      document.getElementById("stage").textContent = now.stage;
      document.getElementById("percent").textContent = `${Math.round(now.share * 100)}%`;
      if (now.state === "finished") {
        mark("results_shown"); // here, because the Results page is not recorded
        return location.assign(withCampaign("/results"));
      }
      if (now.state === "failed") {
        for (const lane of lanes) {
          if (now.failed.includes(lane.name))
            lane.problem =
              "We could not analyse this clip. Check it against the filming guide, or try another one.";
        }
        wait.close();
        show();
        return lanes.find((lane) => lane.problem)?.button.focus();
      }
    }
  } catch (problem) {
    wait.close();
    fail(problem);
  } finally {
    if (!still) gsap.ticker.remove(draw);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (go.disabled) return;
  go.disabled = true;
  const shoes = Object.fromEntries(
    lanes.filter((lane) => lane.clip).map((lane) => [lane.key, lane.shoe.value]),
  );
  try {
    await ask("POST", "/analyse/start", { form: typed(), shoes, campaign });
    mark("analysis_started");
  } catch (problem) {
    show();
    if (problem.over) return fail(problem);
    missing.textContent = problem.message;
    return;
  }
  await watch();
});

// ---- Coming back to the page ----

async function pickUp() {
  if (!hasVisit()) return;
  const state = await ask("GET", "/analyse/visit");
  agreed.checked = true;
  for (const [name, value] of Object.entries(state.form)) {
    if (form.elements[name]) form.elements[name].value = value;
  }
  for (const lane of lanes) lane.shoe.value = state.shoes[lane.key] ?? "";
  accept(state);
  if (state.form.primary_pb || state.form.secondary_pb) suggestPaces().catch(fail);
  if (state.busy) await watch();
}

show();
pickUp().catch(fail);
if (!still) {
  gsap.ticker.add((seconds) => {
    for (const lane of lanes) {
      if (lane.clip) drawLaneRunner(lane, seconds * RUNNING_SPEED[lane.key]);
    }
  });
}
// The browser can bring the page back as it was left, with old clips on it.
addEventListener("pageshow", (event) => event.persisted && location.reload());
