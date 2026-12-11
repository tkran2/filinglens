"""Quantized MiniLM sentence embeddings with deterministic masked mean pooling."""

from pathlib import Path
from urllib.request import urlopen

import numpy as np

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASE = (
    f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}/"
)


class Encoder:
    def __init__(self, cache):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(cache) / "model" / REVISION
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for name in ["tokenizer.json", "onnx/model_quint8_avx2.onnx"]:
            path = folder / Path(name).name
            if not path.exists():
                with urlopen(BASE + name, timeout=120) as response:
                    temp = path.with_suffix(".part")
                    temp.write_bytes(response.read())
                    temp.replace(path)
            paths.append(path)
        self.tokenizer = Tokenizer.from_file(str(paths[0]))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(paths[1]), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), 16):
            ids = order[start : start + 16]
            tokens = self.tokenizer.encode_batch([texts[i] for i in ids])
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            tensors = {
                "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask),
            }
            hidden = self.model.run(
                None, {k.name: tensors[k.name] for k in self.model.get_inputs()}
            )[0]
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            vectors[ids] = pooled / np.maximum(
                np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9
            )
        return vectors
