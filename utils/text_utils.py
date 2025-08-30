import os, re, glob
from typing import List, Dict

def read_notes(notes_dir: str) -> List[Dict]:
    files = sorted(glob.glob(os.path.join(notes_dir, "**/*"), recursive=True))
    out = []
    for p in files:
        if os.path.isdir(p): 
            continue
        if not any(p.lower().endswith(ext) for ext in [".txt",".md",".markdown",".log"]):
            continue
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
            if txt.strip():
                out.append({"path": p, "text": normalize_ws(txt)})
        except Exception:
            pass
    return out

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= n: break
        start = end - overlap
        if start < 0: start = 0
    return chunks

def batched(iterable, batch_size=64):
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
