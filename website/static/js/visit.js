// Talks to the server about this visitor's clips (website/analyse.py).
// The visit's code stays in this tab only: closing the tab forgets it.
const KEY = "strideo-visit";
let code = stored();

// A browser that blocks site data refuses even to look.
function stored() {
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

export const hasVisit = () => Boolean(code);

function remember(value) {
  code = value;
  try {
    if (value) sessionStorage.setItem(KEY, value);
    else sessionStorage.removeItem(KEY);
  } catch {
    // stored() tells.
  }
}

// What went wrong, in words for the visitor. `over`: the clips were deleted.
export class Problem extends Error {
  constructor(message, status) {
    super(message);
    this.over = status === 410;
    this.status = status;
  }
}

const NO_ANSWER = "We could not reach the server. Check your connection and try again.";

function readAnswer(status, text) {
  if (status >= 200 && status < 300) return text;
  if (status === 410) remember(null);
  let message = "Something went wrong on our side. Try again.";
  try {
    message = JSON.parse(text).problem ?? message;
  } catch {
    // Not an answer of ours, so the general message stands.
  }
  throw new Problem(message, status);
}

// Reads a file while telling how much of it has arrived.
async function readFile(answer, onShare) {
  const size = Number(answer.headers.get("Content-Length"));
  if (!onShare || !size) return answer.blob();
  const parts = [];
  const reader = answer.body.getReader();
  for (let got = 0; ; onShare(Math.min(got / size, 1))) {
    const { done, value } = await reader.read();
    if (done) return new Blob(parts, { type: answer.headers.get("Content-Type") });
    parts.push(value);
    got += value.length;
  }
}

const readText = (answer) => answer.text();

async function send(method, path, data, read = readText) {
  const headers = {};
  if (code) headers["X-Strideo-Visit"] = code;
  if (data) headers["Content-Type"] = "application/json";
  let answer, content;
  try {
    // A saved results file is sent as it is.
    const body = data instanceof Blob ? data : data && JSON.stringify(data);
    answer = await fetch(path, { method, headers, body });
    content = await (answer.ok ? read : readText)(answer);
  } catch {
    throw new Problem(NO_ANSWER, 0);
  }
  return readAnswer(answer.status, content);
}

export const ask = async (method, path, data) => JSON.parse(await send(method, path, data));
export const askPage = (path, file) => send(file ? "POST" : "GET", path, file);
export const askFile = (path, file, onShare) =>
  send(file ? "POST" : "GET", path, file, (answer) => readFile(answer, onShare));

export async function begin() {
  remember((await ask("POST", "/analyse/visit", { agreed: true })).code);
  if (stored() === code) return;
  // The Results page is another page, so it could never find the results.
  await finish();
  throw new Problem(
    `Your browser blocks site data here, so your results would be lost. Open ${location.origin} in its own tab, or allow site data.`,
    0,
  );
}

export async function finish() {
  sending.forEach((request) => request.abort());
  if (code) await ask("DELETE", "/analyse/visit");
  remember(null);
}

const sending = new Set();

// XMLHttpRequest and not fetch, because only it reports how much was sent.
export function upload(lane, file, onShare) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("PUT", `/analyse/clips/${lane}`);
    request.setRequestHeader("X-Strideo-Visit", code);
    // Not in the address: servers write addresses in their logs.
    request.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
    request.upload.onprogress = (event) => onShare(event.loaded / event.total);
    request.onerror = () => reject(new Problem(NO_ANSWER, 0));
    request.onload = () => {
      try {
        resolve(JSON.parse(readAnswer(request.status, request.responseText)));
      } catch (problem) {
        reject(problem);
      }
    };
    request.onabort = () => reject(new Problem("", 0));
    request.onloadend = () => sending.delete(request);
    sending.add(request);
    request.send(file);
  });
}
