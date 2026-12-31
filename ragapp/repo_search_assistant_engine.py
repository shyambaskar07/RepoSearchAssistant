import math
import re
from collections import Counter
import numpy as np
from .models import UploadedFile

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())

def embed_text(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token in _tokenize(text):
        vec[hash(token) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def embed_batch(texts: list[str]) -> np.ndarray:
    docs = [_tokenize(t) for t in texts]
    n_docs = len(docs)
    df = Counter()
    for tokens in docs:
        df.update(set(tokens))
    vocab = {term: idx for idx, term in enumerate(df)}
    if not vocab:
        return np.zeros((n_docs, 1), dtype=np.float32)

    vecs = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for i, tokens in enumerate(docs):
        if not tokens:
            continue
        tf = Counter(tokens)
        for term, count in tf.items():
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            vecs[i, vocab[term]] = (count / len(tokens)) * idf

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0)

def search_similar_file(content: str, top_k: int = 5):
    files = list(UploadedFile.objects.exclude(text__isnull=True).exclude(text=""))
    if not files:
        return []
    all_embs = embed_batch([content] + [f.text for f in files])
    query_emb = all_embs[0]
    file_embs = all_embs[1:]
    sims = np.dot(file_embs, query_emb)
    results = []
    for i in sims.argsort()[::-1][:top_k]:
        idx = i.item()
        results.append({
            "name": files[idx].name,
            "similarity": round(float(sims[idx]), 3),
            "text": files[idx].text[:300],
        })
    return results
