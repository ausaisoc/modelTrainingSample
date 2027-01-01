const byId = (id) => document.getElementById(id);
const form = document.querySelector("form");
const prompt = byId("question"),
  run = byId("run"),
  limit = byId("limit");
const answer = byId("answer"),
  progress = byId("progress"),
  copy = byId("copy");
let busy = false,
  ready = false,
  worker;

function status(label, mode = "ready") {
  document.querySelector(".bench").className = "bench " + mode;
  byId("status").textContent = label;
}
function error(message) {
  byId("notice").hidden = false;
  byId("notice").textContent = message;
  if (!ready) status("Load failed", "error");
  else status("Ready");
  progress.hidden = true;
  idle();
}
function idle() {
  busy = false;
  run.disabled = false;
  run.innerHTML = ready ? "Run <span>↵</span>" : "Retry";
  limit.disabled = false;
  prompt.readOnly = false;
  copy.disabled = answer.classList.contains("empty");
}
function load() {
  if (location.protocol === "file:") {
    error("Use the supplied launcher to open the player on localhost.");
    return;
  }
  worker?.terminate();
  ready = false;
  byId("notice").hidden = true;
  run.disabled = true;
  status("Loading model", "");
  progress.hidden = false;
  progress.removeAttribute("value");
  worker = new Worker("worker.js", { type: "module" });
  worker.onerror = (e) => {
    ready = false;
    error(e.message || "The inference worker failed to load.");
  };
  worker.onmessage = ({ data }) => {
    switch (data.type) {
      case "progress":
        progress.value = data.loaded / data.total;
        status(
          data.loaded === data.total
            ? "Preparing model"
            : "Loading · " + Math.floor(100 * progress.value) + "%",
          "",
        );
        break;
      case "ready":
        ready = true;
        status("Ready");
        progress.hidden = true;
        idle();
        break;
      case "token":
        answer.classList.remove("empty");
        answer.textContent = data.text;
        byId("count").textContent = data.count + data.prompt;
        byId("first").textContent = Math.round(data.ms);
        byId("rate").textContent = data.rate?.toFixed(1) || "—";
        status("Generating");
        break;
      case "done":
        if (answer.classList.contains("empty"))
          answer.textContent = data.stopped
            ? "Stopped before the first token."
            : "The model ended this reply immediately.";
        status(data.stopped ? "Stopped" : "Ready");
        idle();
        break;
      case "error":
        if (answer.classList.contains("empty")) answer.textContent = "No response generated.";
        error(data.error);
    }
  };
  worker.postMessage({ action: "init" });
}

for (const example of document.querySelectorAll(".examples button")) {
  example.onclick = () => {
    if (!busy) {
      prompt.value = example.textContent;
      prompt.focus();
    }
  };
}
prompt.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!run.disabled && !busy) form.requestSubmit();
  }
};
run.addEventListener("click", (e) => {
  if (!ready) {
    e.preventDefault();
    load();
  }
});
form.onsubmit = (e) => {
  e.preventDefault();
  if (busy) {
    worker.postMessage({ action: "stop" });
    run.disabled = true;
    return;
  }
  if (!ready) return;
  busy = true;
  status("Reading prompt", "");
  byId("notice").hidden = true;
  byId("notice").textContent = "";
  answer.classList.add("empty");
  answer.textContent = "Generating…";
  copy.disabled = true;
  copy.textContent = "Copy";
  limit.disabled = true;
  prompt.readOnly = true;
  byId("first").textContent = byId("rate").textContent = "—";
  byId("count").textContent = "0";
  run.innerHTML = "Stop <span>■</span>";
  worker.postMessage({ action: "run", text: prompt.value, limit: Number(limit.value) });
};
copy.onclick = async () => {
  try {
    await navigator.clipboard.writeText(answer.textContent);
    copy.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(answer);
    const s = getSelection();
    s.removeAllRanges();
    s.addRange(range);
    copy.textContent = "Selected";
  }
};
load();
