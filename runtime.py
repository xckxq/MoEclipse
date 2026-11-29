"""Model binding and local helpers for the verified replay path."""

from pathlib import Path
import socket

import readout
from engine.shares import write_words

HIDDEN, LAYERS = 2048, 16
F = 1 << 20

ADAPTER_HASH = "9e1b0a2c7931ffa941ac9ac116cf6ece25e5aa3f6bda1533d8eed61f87a7583e"
MODEL_FILES = {
    "config.json": "272998dd7ba4846dcc682f0b5a46144f4bcd9dde8e94d2f17bd8e5cf2f23d6ce",
    "model.safetensors.index.json": "0e2e1e0d8d357ac7af817cff28410c3dbad398f060c517a433e4076b2aae5579",
    "tokenizer.json": "d1e645ebd850d79567e531a3c103ac575d8e9cf45fa941420afc584b293438ea",
    "model-00001-of-00003.safetensors": "61874210ca7c360f43f8c622cecc12441083d40190eae3b56bc9d6e1c0a30c1e",
    "model-00002-of-00003.safetensors": "c523a43b8a17269d5fab33395048a83633f4d1d89c1958570cea738e2bbe80c9",
    "model-00003-of-00003.safetensors": "97ae01e3519c52e63a018bca96ab17a89c4cd5cab1c6d742efed0fa5c0e2bb17",
}


def local_public_inputs(model, directory, *, tokens):
    import numpy as np

    vocab = readout.VOCAB
    if len(tokens) != 5 or any(not 0 <= token < vocab for token in tokens):
        raise ValueError("Expected five valid input token IDs")
    directory.mkdir()
    embeddings = model.array("model.embed_tokens.weight", (vocab, HIDDEN))
    embedding = directory / "embedding.r128"
    write_words(embedding, model.quantize(embeddings[list(tokens)]).ravel().tolist())
    freq = 1 / (10000.0 ** (np.arange(0, 128, 2, dtype=np.float32) / 128))
    angles = np.arange(len(tokens), dtype=np.float32)[:, None] * freq[None, :]
    angles = np.concatenate((angles, angles), axis=1)
    rope = np.rint(np.concatenate((np.cos(angles), np.sin(angles)), axis=1) * F).astype(np.int64).ravel().tolist()
    constants = []
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}"
        value = {"rope": rope}
        for key, suffix, width in (
            ("input_gamma", "input_layernorm.weight", HIDDEN),
            ("post_gamma", "post_attention_layernorm.weight", HIDDEN),
            ("q_gamma", "self_attn.q_norm.weight", HIDDEN),
            ("k_gamma", "self_attn.k_norm.weight", HIDDEN),
        ):
            value[key] = model.q20(prefix + "." + suffix, (width,))
        constants.append(value)
    return embedding, constants


def model_identity(model, adapter, *, verify_weights=False):
    pins = {model / name: checksum for name, checksum in MODEL_FILES.items()}
    pins[adapter] = ADAPTER_HASH
    identity = {}
    for path, expected in pins.items():
        if (verify_weights or path.suffix != ".safetensors") and readout.digest(path) != expected:
            raise RuntimeError(f"File differs from the pinned model or LoRA: {path.name}")
        st = path.stat()
        identity[str(path)] = [st.st_size, st.st_mtime_ns]
    return identity


def loopback_bytes():
    interfaces = Path("/proc/net/dev").read_text().splitlines()[2:]
    if [line.partition(":")[0].strip() for line in interfaces] != ["lo"]:
        raise RuntimeError("Run inference in an isolated loopback namespace")
    return int(interfaces[0].partition(":")[2].split()[8])


def available_port(offsets=(0,1,2,3),*,start=10031,stop=28000):
    # Four-port block, wildcard bind, no probes sent to existing processes.
    for port in range(start,stop,7):
        probes=[]
        try:
            for offset in offsets:
                probe=socket.socket();probes.append(probe);probe.bind(('0.0.0.0',port+offset))
            return port
        except OSError:pass
        finally:
            for probe in probes:probe.close()
    raise RuntimeError('no isolated VM port block')
