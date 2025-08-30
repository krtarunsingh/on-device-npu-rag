import os, pickle, numpy as np
from typing import List, Dict
from rank_bm25 import BM25Okapi
import faiss

def build_bm25(corpus_texts: List[str]) -> BM25Okapi:
    tokenized = [t.lower().split() for t in corpus_texts]
    return BM25Okapi(tokenized)

def save_index(index_dir: str, index: faiss.Index, meta: Dict, bm25_data: Dict):
    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, "vectors.faiss"))
    with open(os.path.join(index_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    with open(os.path.join(index_dir, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25_data, f)

def load_index(index_dir: str):
    index = faiss.read_index(os.path.join(index_dir, "vectors.faiss"))
    meta = pickle.load(open(os.path.join(index_dir, "meta.pkl"), "rb"))
    bm25_data = pickle.load(open(os.path.join(index_dir, "bm25.pkl"), "rb"))
    bm25 = BM25Okapi(bm25_data["tokenized"])
    return index, meta, bm25, bm25_data["texts"]

def hybrid_search(query: str, qvec: np.ndarray, index, meta, bm25, texts: List[str], top_k=6, alpha=0.6) -> List[Dict]:
    # Vector
    D, I = index.search(qvec.astype("float32"), top_k*4)
    vec_hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0: continue
        vec_hits.append({"score": float(score), "text": meta["chunks"][idx]["text"], "path": meta["chunks"][idx]["path"], "chunk_id": idx, "mode": "vector"})
    # BM25
    tokenized = query.lower().split()
    bm_scores = bm25.get_scores(tokenized)
    top_bm = np.argsort(bm_scores)[::-1][:top_k*4]
    bm_hits = [{"score": float(bm_scores[i]), "text": texts[i], "path": meta["chunks"][i]["path"], "chunk_id": i, "mode": "bm25"} for i in top_bm]
    # Fusion + dedup
    hits = vec_hits + bm_hits
    seen = set(); fused = []
    for h in hits:
        key = (h["chunk_id"], h["path"])
        if key in seen: continue
        seen.add(key); fused.append(h)
    # Normalize
    if fused:
        vs = [h["score"] for h in fused if h["mode"]=="vector"]
        bs = [h["score"] for h in fused if h["mode"]=="bm25"]
        vmin,vmax = (min(vs),max(vs)) if vs else (0,1)
        bmin,bmax = (min(bs),max(bs)) if bs else (0,1)
        def norm(h):
            if h["mode"]=="vector":
                return (h["score"]-vmin)/(vmax-vmin+1e-9)
            return (h["score"]-bmin)/(bmax-bmin+1e-9)
        for h in fused:
            h["fused"] = norm(h)
        fused.sort(key=lambda x: x["fused"], reverse=True)
    return fused[:top_k]
