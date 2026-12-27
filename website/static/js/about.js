// The contact form on the About page. Google's spam check loads when a visitor
// opens the form, not before.
import "./site.js";
import { ask } from "./visit.js";

const open = document.getElementById("open-form");
const form = document.getElementById("message-form");

if (form) {
  const problem = document.getElementById("message-problem");
  const send = form.querySelector("button[type=submit]");
  const box = document.getElementById("robot");
  let check = null; // the number Google gives the box, once it is there

  function showCheck() {
    window.strideoCheckReady = () => {
      check = grecaptcha.render(box, {
        sitekey: box.dataset.key,
        size: box.clientWidth < 304 ? "compact" : "normal",
      });
    };
    const script = document.createElement("script");
    script.src =
      "https://www.google.com/recaptcha/api.js?onload=strideoCheckReady&render=explicit&hl=en";
    script.async = true;
    script.onerror = () => {
      problem.textContent = "The spam check did not load. Use the email address instead.";
    };
    document.head.append(script);
  }

  open.hidden = false;
  open.addEventListener("click", () => {
    form.hidden = false;
    open.hidden = true;
    form.elements.name.focus();
    showCheck();
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    problem.textContent = "";
    const token = check === null ? "" : grecaptcha.getResponse(check);
    if (!token) {
      problem.textContent = 'Tick "I\'m not a robot" first.';
      return;
    }
    send.disabled = true;
    try {
      await ask("POST", "/about/message", { ...Object.fromEntries(new FormData(form)), token });
      const sent = document.getElementById("message-sent");
      form.hidden = true;
      form.reset();
      sent.hidden = false;
      sent.focus();
    } catch (wrong) {
      problem.textContent = wrong.message;
      grecaptcha.reset(check); // each tick counts once
    } finally {
      send.disabled = false;
    }
  });
}
