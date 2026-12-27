"""Export a V1 inference directory to GGUF, then read and check every tensor."""

import argparse
import os
import tempfile
from pathlib import Path

import torch

import gguf
from v1_io import ARCH, CONTEXT, STEPS, VOCAB, bundle, checksum, gguf_model, require


def convert(source, destination, precision):
    stage, weights, tokens, merges = bundle(source)
    require(not destination.exists(), "Choose a new output file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    quant = precision == "Q8_0"
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / destination.name
        writer = gguf.GGUFWriter(path, arch=ARCH)
        writer.add_type("model")
        writer.add_name("EscarpmentLLM-100M " + stage)
        writer.add_file_type(
            int(gguf.LlamaFileType.MOSTLY_Q8_0 if quant else gguf.LlamaFileType.ALL_F32)
        )
        if quant:
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        writer.add_context_length(CONTEXT)
        writer.add_embedding_length(512)
        writer.add_block_count(8)
        writer.add_feed_forward_length(544)
        writer.add_expert_count(8)
        writer.add_expert_used_count(2)
        writer.add_expert_shared_count(1)
        writer.add_head_count(8)
        writer.add_head_count_kv(2)
        writer.add_layer_norm_rms_eps(1e-6)
        writer.add_rope_dimension_count(64)
        writer.add_rope_freq_base(10000.0)
        writer.add_vocab_size(VOCAB)
        writer.add_string(ARCH + ".stage", stage)
        writer.add_string(
            ARCH + ".source_sha256", checksum(source / "model.safetensors")
        )
        writer.add_string(ARCH + ".precision", precision)
        writer.add_bool(ARCH + ".tied_output", True)
        for k, v in {
            "version": 1,
            "step": STEPS[stage],
            "loop_count": 2,
            "residual_streams": 4,
            "delta_chunk_size": 32,
            "conv_kernel_size": 4,
            "index_block_size": 4,
            "index_top_k": 32,
        }.items():
            writer.add_uint32(ARCH + "." + k, v)
        writer.add_array(
            ARCH + ".mixer_types", ["delta", "delta", "delta", "sparse_attention"] * 2
        )
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("gpt-2")
        writer.add_token_list(tokens)
        writer.add_token_types([3, 3, 3, 2, 3] + [1] * (VOCAB - 5))
        writer.add_token_merges(merges)
        writer.add_bos_token_id(0)
        writer.add_pad_token_id(1)
        writer.add_eos_token_id(2)
        writer.add_unk_token_id(3)
        writer.add_mask_token_id(4)
        writer.add_add_bos_token(False)
        writer.add_add_eos_token(False)
        quantized = set()
        for name, w in sorted(weights.items()):
            data = w.contiguous().numpy()
            require(torch.isfinite(w).all().item(), "Nonfinite source tensor")
            if (
                quant
                and w.ndim > 1
                and w.shape[-1] % 32 == 0
                and ".router." not in name
            ):
                typ = gguf.GGMLQuantizationType.Q8_0
                writer.add_tensor(name, gguf.quantize(data, typ), raw_dtype=typ)
                quantized.add(name)
            else:
                writer.add_tensor(name, data)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        loaded, copy, tok, pairs = gguf_model(path)
        require(
            stage == loaded and tokens == tok and pairs == merges,
            "GGUF tokenizer mismatch",
        )
        for name, w in weights.items():
            if name in quantized:
                qtype = gguf.GGMLQuantizationType.Q8_0
                expected = gguf.dequantize(gguf.quantize(w.numpy(), qtype), qtype)
                w = torch.from_numpy(expected)
            require(torch.equal(w, copy[name]), "GGUF mismatch " + name)
        os.replace(path, destination)
    print(
        destination.name,
        len(weights),
        "tensors verified,",
        len(quantized),
        "quantized",
        checksum(destination),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--precision", choices=["F32", "Q8_0"], default="F32")
    args = parser.parse_args()
    torch.set_num_threads(2)
    convert(args.source, args.destination, args.precision)
