import os
import requests
import numpy as np
from .models import UploadedFile

HF_API_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"

def embed_text(text: str) -> np.ndarray:
    return embed_batch([text])[0]

def embed_batch(texts: list[str]) -> np.ndarray:
    headers = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}
    response = requests.post(
        HF_API_URL,
        headers=headers,
        json={"inputs": [t[:2000] for t in texts], "options": {"wait_for_model": True}},
        timeout=60,
    )
    response.raise_for_status()
    vecs = np.array(response.json(), dtype=np.float32)
    if vecs.ndim == 3:
        vecs = vecs.mean(axis=1)
    elif vecs.ndim == 1:
        vecs = vecs.reshape(1, -1)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0)

def search_similar_file(content: str, top_k: int = 5):
    query_emb = embed_text(content)
    results = []
    for obj in UploadedFile.objects.exclude(vector__isnull=True):
        vec = np.frombuffer(obj.vector, dtype=np.float32)
        if vec.shape == query_emb.shape:
            sim = float(np.dot(query_emb, vec))
            results.append({"name": obj.name, "similarity": round(sim, 3), "text": obj.text[:300]})
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:top_k]
