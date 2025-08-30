import os, argparse, numpy as np, faiss
from utils.text_utils import read_notes, chunk_text
from embedder_onnx import ORTEmbedder
from retriever import build_bm25, save_index

def main(notes_dir: str, embedder_dir: str, index_dir: str, chunk_size: int = 900, overlap: int = 150):
    docs = read_notes(notes_dir)
    if not docs:
        print("No notes found in", notes_dir)
        return
    chunks = []
    for d in docs:
        for ch in chunk_text(d["text"], chunk_size, overlap):
            chunks.append({"path": d["path"], "text": ch})
    print(f"[OK] {len(chunks)} chunks from {len(docs)} files.")
    emb = ORTEmbedder(embedder_dir)
    vecs = emb.encode([c["text"] for c in chunks], max_length=256, batch_size=64)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs.astype("float32"))
    texts = [c["text"] for c in chunks]
    bm25 = build_bm25(texts)
    meta = {"chunks": chunks, "embedding_dim": vecs.shape[1]}
    bm25_data = {"texts": texts, "tokenized": [t.lower().split() for t in texts]}
    save_index(index_dir, index, meta, bm25_data)
    print("[OK] Index saved to", index_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes_dir", default="./data/notes")
    ap.add_argument("--embedder_dir", required=True)
    ap.add_argument("--index_dir", default="./storage")
    ap.add_argument("--chunk_size", type=int, default=900)
    ap.add_argument("--overlap", type=int, default=150)
    args = ap.parse_args()
    main(args.notes_dir, args.embedder_dir, args.index_dir, args.chunk_size, args.overlap)
