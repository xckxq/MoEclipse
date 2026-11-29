"""Independent CPU FP32 reference for the public five-token input."""

import argparse
import json
import os
from pathlib import Path
import time

from replay import PROMPT, PROMPT_IDS
from runtime import ADAPTER_HASH, model_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_identity(args.model, args.adapter)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import OlmoeConfig
    from transformers.models.olmoe import modeling_olmoe as hf

    start = time.monotonic()
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(4)
    adapter = torch.load(args.adapter, map_location="cpu", weights_only=True)
    if len(adapter) != 6144 or any(tensor.dtype != torch.float32 for tensor in adapter.values()):
        raise ValueError("The norm and LoRA reference require the pinned FP32 weights")
    index = json.loads((args.model / "model.safetensors.index.json").read_bytes())["weight_map"]
    config = OlmoeConfig.from_pretrained(str(args.model), local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if tuple(tokenizer.encode(PROMPT, add_special_tokens=False).ids) != PROMPT_IDS:
        raise ValueError("Tokenization differs from the fixed request")

    def tensor(key):
        with safe_open(str(args.model / index[key]), framework="pt", device="cpu") as reader:
            return reader.get_tensor(key).float()

    with torch.inference_mode():
        hidden = tensor("model.embed_tokens.weight")[list(PROMPT_IDS)][None]
        positions = torch.arange(len(PROMPT_IDS))[None]
        rotary = hf.OlmoeRotaryEmbedding(config, device="cpu")
        count = len(PROMPT_IDS)
        mask = torch.triu(torch.full((1, 1, count, count), float("-inf")), diagonal=1)
        norm = hf.OlmoeRMSNorm(2048, eps=config.rms_norm_eps)
        for layer in range(config.num_hidden_layers):
            prefix = f"model.layers.{layer}."
            norm.weight.copy_(tensor(prefix + "input_layernorm.weight"))
            attention = hf.OlmoeAttention(config, layer).eval()
            attn_prefix = prefix + "self_attn."
            attention.load_state_dict({key[len(attn_prefix):]: tensor(key) for key in index
                                       if key.startswith(attn_prefix)}, strict=True)
            hidden = hidden + attention(norm(hidden), attention_mask=mask, position_ids=positions,
                                        position_embeddings=rotary(hidden, positions), use_cache=False)[0]
            norm.weight.copy_(tensor(prefix + "post_attention_layernorm.weight"))
            post = norm(hidden)[0]
            probability = torch.softmax(torch.nn.functional.linear(post, tensor(prefix + "mlp.gate.weight")), dim=-1)
            weights, ids = torch.topk(probability, 8, dim=-1)
            if config.norm_topk_prob:
                weights = weights / weights.sum(dim=-1, keepdim=True)
            combined = torch.zeros_like(post)
            for expert in torch.unique(ids).tolist():
                rows, ranks = torch.where(ids == expert)

                def project(value, name):
                    key = prefix + f"mlp.experts.{expert}.{name}_proj"
                    return torch.nn.functional.linear(value, tensor(key + ".weight")) + 2 * (
                        torch.nn.functional.linear(torch.nn.functional.linear(value, adapter[key + ".lora_A"]),
                                                   adapter[key + ".lora_B"]))

                value = post[rows]
                gate, up = project(value, "gate"), project(value, "up")
                down = project(torch.nn.functional.silu(gate) * up, "down")
                combined.index_add_(0, rows, down * weights[rows, ranks, None])
            hidden = hidden + combined[None]
        norm.weight.copy_(tensor("model.norm.weight"))
        logits = torch.nn.functional.linear(norm(hidden)[0, -1], tensor("lm_head.weight"))
        token = int(logits.argmax())
    result = dict(prompt=PROMPT, token_ids=PROMPT_IDS, predicted_id=token, token=tokenizer.decode([token]),
                  gold="Paris", dtype="true FP32, no autocast", adapter_sha256=ADAPTER_HASH,
                  readout_rows=logits.numel(), secure_hidden_states_read=0, seconds=time.monotonic() - start)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
