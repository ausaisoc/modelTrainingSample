import { Decoder } from "./decoder.js";
const model = new Decoder();
let active = false,
  stop = false,
  loaded = false;
self.onmessage = async ({ data }) => {
  const { action, text, limit } = data;
  if (action === "stop") {
    stop = true;
    return;
  }
  if (active) return;
  active = true;
  stop = false;
  try {
    if (!loaded) {
      await model.init((loaded, total) => postMessage({ type: "progress", loaded, total }));
      loaded = true;
      postMessage({ type: "ready", bytes: model.config.bytes });
    }
    if (action === "run") {
      const ids = await model.generate(
        text,
        limit,
        (stats) => postMessage({ type: "token", ...stats }),
        () => stop,
      );
      postMessage({ type: "done", stopped: stop, ids });
    }
  } catch (e) {
    postMessage({ type: "error", error: e.message || String(e) });
  } finally {
    active = false;
  }
};
