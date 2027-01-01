import { Decoder } from "./decoder.js";
const model = new Decoder();
self.onmessage = async ({ data }) => {
  try {
    const t = performance.now();
    await model.init(() => {});
    const ready = performance.now() - t;
    const ids = model
      .prompt("what can you tell me about the sea and the rivers of australia? ".repeat(10))
      .ids.slice(0, 96);
    if (data.parity) {
      const { ids } = model.prompt("Café — WHAT is an island? 😊");
      const seq = [
        ...model.prompt(
          "what can you tell me about the sea and the rivers of australia? ".repeat(10),
        ).ids,
        ...model.prompt("Why is the sky blue?").ids,
        2,
        ...model.prompt("Tell me about water. ".repeat(100)).ids,
      ].slice(0, 512);
      const choices = [];
      for (const id of seq) {
        const y = await model.step(id);
        let best = 0;
        for (let j = 1; j < y.length; j++) if (y[j] > y[best]) best = j;
        choices.push(best);
      }
      postMessage({ type: "done", ids, choices });
      return;
    }
    const samples = [];
    let logits;
    for (let r = 0; r < 6; r++) {
      model.reset();
      const start = performance.now();
      let decode;
      for (let i = 0; i < 96; i++) {
        if (i === 32) decode = performance.now();
        logits = await model.step(ids[i], i >= 31);
      }
      samples.push([decode - start, 64000 / (performance.now() - decode)]);
    }
    postMessage({ type: "done", ready, samples, logits: Array.from(logits.slice(0, 3)) });
  } catch (e) {
    postMessage({ type: "error", error: String(e) });
  }
};
