import os, numpy as np
import onnxruntime as ort
from typing import List
from provider import pick_providers
from transformers import AutoTokenizer
from utils.text_utils import batched

class ORTEmbedder:
    def __init__(self, model_dir: str, prefer_qnn: bool = True, prefer_dml: bool = True):
        self.model_dir = model_dir
        model_path = os.path.join(model_dir, "model.onnx")
        if not os.path.exists(model_path):
            alt = os.path.join(model_dir, "encoder_model.onnx")
            model_path = alt if os.path.exists(alt) else os.path.join(model_dir, "model.onnx")
        providers, so = pick_providers(prefer_qnn, prefer_dml)
        self.sess = ort.InferenceSession(model_path, providers=providers, sess_options=so)
        self.tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)

    def _pool(self, last_hidden_state: np.ndarray) -> np.ndarray:
        cls = last_hidden_state[:,0,:]
        norms = np.linalg.norm(cls, axis=1, keepdims=True) + 1e-12
        return cls / norms

    def encode(self, texts: List[str], max_length: int = 256, batch_size: int = 64) -> np.ndarray:
        outs = []
        for batch in batched(texts, batch_size=batch_size):
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="np")
            out = self.sess.run(None, {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
            vecs = self._pool(out[0]).astype("float32")
            outs.append(vecs)
        return np.vstack(outs)
