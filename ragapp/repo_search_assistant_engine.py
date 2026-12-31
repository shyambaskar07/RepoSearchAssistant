import os
import requests
import numpy as np

HF_API_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"

def embed_text(text: str) -> np.ndarray:
    headers = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}
    response = requests.post(
        HF_API_URL,
        headers=headers,
        json={"inputs": text[:2000], "options": {"wait_for_model": True}},
        timeout=30,
    )
    response.raise_for_status()
    vec = np.array(response.json(), dtype=np.float32)
    if vec.ndim > 1:
        vec = vec.mean(axis=0)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec
