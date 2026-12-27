// Visitor statistics, and only with the visitor's permission.
//
// Microsoft Clarity shows where people get stuck. Nothing of it loads until
// the visitor chooses "Allow", and nothing at all when the server has no
// Clarity number (layout.html puts it on the <html> element). The parts of a
// page marked data-clarity-mask reach it as blanks. Attributes do not, and the
// charts hold results in theirs, so the Results page is never recorded.
const { clarity: project, campaign, notRecorded } = document.documentElement.dataset;
const KEY = "strideo_analytics_consent"; // the name in the cookie policy

// The browser may refuse storage. The question then comes back on each page.
function choice(value) {
  try {
    if (value === undefined) return localStorage.getItem(KEY);
    if (value === null) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, value);
  } catch {
    // Nothing to do: see above.
  }
  return null;
}

// ---- Clarity ----

let loaded = false;

function load() {
  if (notRecorded !== undefined) return;
  if (!loaded) {
    loaded = true;
    // Clarity's own script picks up what waits in this queue.
    window.clarity ??= function () {
      (window.clarity.q ??= []).push(arguments);
    };
    const script = document.createElement("script");
    script.async = true;
    script.src = `https://www.clarity.ms/tag/${encodeURIComponent(project)}`;
    document.head.append(script);
  }
  clarity("consentv2", { ad_Storage: "denied", analytics_Storage: "granted" });
  if (campaign) clarity("set", "src", campaign);
}

// Notes a step of the visit: upload_started, analysis_started, results_shown.
export function mark(step) {
  if (loaded) clarity("event", step);
}

// ---- The question ----

const question = document.getElementById("consent");

function answer(value) {
  choice(value);
  question.hidden = true;
  if (value === "granted") load();
}

if (question) {
  question.querySelector(".allow").addEventListener("click", () => answer("granted"));
  question.querySelector(".refuse").addEventListener("click", () => answer("denied"));
  document.getElementById("preferences").addEventListener("click", () => {
    choice(null);
    if (loaded) {
      clarity("consent", false); // erases its cookies, but goes on without them
      location.reload(); // so start the page again without it, and ask
      return;
    }
    question.hidden = false;
    question.querySelector("button").focus();
  });
  const before = choice();
  if (before === "granted") load();
  else question.hidden = before === "denied";
}

// ---- The post a visitor came from ----

// Our own posts link here with ?src=. The tag travels in the links from page
// to page, so that nothing has to be stored for it.
export function withCampaign(address) {
  if (!campaign) return address;
  const url = new URL(address, location.href);
  url.searchParams.set("src", campaign);
  return url.href;
}

if (campaign) {
  document.addEventListener(
    "click",
    (event) => {
      const link = event.target.closest("a[href]");
      if (link?.origin === location.origin) link.href = withCampaign(link.href);
    },
    true,
  );
}

export { campaign };
