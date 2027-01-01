import { build } from "esbuild";
import { mkdir, readFile, copyFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const model = process.argv[2] || "models";
await mkdir("dist", { recursive: true });
const data = JSON.parse(await readFile(model + "/decoder.json"));
for (const [file, hash] of [
  ["model.onnx", data.sha256],
  ["tokenizer.json", data.tokenizer_sha256],
]) {
  if (
    createHash("sha256")
      .update(await readFile(model + "/" + file))
      .digest("hex") !== hash
  )
    throw new Error("Wrong checksum for " + file);
  await copyFile(model + "/" + file, "dist/" + file);
}
await copyFile(model + "/decoder.json", "dist/decoder.json");
for (const file of [
  "index.html",
  "app.js",
  "style.css",
  "mark.svg",
  "ridge.svg",
  "launch.py",
  "Play.command",
])
  await copyFile(file, "dist/" + file);
for (const ext of ["wasm", "mjs"]) {
  const name = "ort-wasm-simd-threaded." + ext;
  await copyFile("node_modules/onnxruntime-web/dist/" + name, "dist/" + name);
}
const result = await build({
  metafile: true,
  entryPoints: ["worker.js"],
  bundle: true,
  platform: "browser",
  // Bundle only the tokenizer entry point of the pinned Transformers.js version.
  // The top-level browser bundle also contains an unused registry of model classes.
  alias: { "@huggingface/transformers": "./node_modules/@huggingface/transformers/src/tokenization_utils.js" },
  plugins: [
    {
      name: "transformers-browser",
      setup(builder) {
        // Disable the same Node-only file and runtime adapters as the upstream web build.
        builder.onResolve({ filter: /^(node:(fs|path|url|stream(\/promises)?)|\.\/onnx-node\.js)$/ }, (args) =>
          args.importer.includes("@huggingface/transformers/src/")
            ? { path: args.path, namespace: "node-only" }
            : undefined,
        );
        builder.onLoad({ filter: /.*/, namespace: "node-only" }, () => ({
          contents: "export default {}; export const Readable = null, pipeline = null;",
        }));
      },
    },
  ],
  format: "esm",
  target: "es2022",
  conditions: ["onnxruntime-web-use-extern-wasm"],
  minify: true,
  outfile: "dist/worker.js",
  legalComments: "eof",
});
const notices = [
  "EscarpmentLLM V1.1 player. The software notices below cover the code. No open licence is granted here for model weights or training data.",
];
for (const file of ["../LICENSE", "ORT-LICENSE.txt", "ORT-NOTICES.txt"]) {
  notices.push(await readFile(file, "utf8"));
}
const packages = new Set(
  Object.keys(result.metafile.inputs)
    .map((x) => x.match(/^node_modules\/(?:@[^/]+\/)?[^/]+/)?.[0])
    .filter(Boolean),
);
for (const dir of packages) {
  if (dir.includes("onnxruntime")) continue;
  const { name, version } = JSON.parse(await readFile(dir + "/package.json", "utf8"));
  const licence = await readFile(dir + "/LICENSE", "utf8").catch(() =>
    readFile(dir + "/LICENSE.md", "utf8"),
  );
  notices.push(name + " " + version + "\n" + licence);
}
await writeFile("dist/notices.txt", notices.join("\n\n"));
