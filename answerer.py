import os, re, requests, orjson
from typing import List, Dict
from rank_bm25 import BM25Okapi

def extractive_answer(question: str, passages: List[str], top_sentences: int = 6) -> str:
    sents = []
    for p in passages:
        for s in re.split(r"(?<=[.!?])\s+", p):
            if s.strip():
                sents.append(s.strip())
    if not sents:
        return "No relevant context found."
    tokenized = [x.lower().split() for x in sents]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(question.lower().split())
    ranked = [s for s,_ in sorted(zip(sents, scores), key=lambda x: x[1], reverse=True)][:top_sentences]
    return " ".join(ranked)

def ollama_generate(prompt: str, model: str = "llama3.2:latest", host: str = "http://localhost:11434", max_tokens: int = 256) -> str:
    try:
        r = requests.post(f"{host}/api/generate", json={"model": model, "prompt": prompt, "temperature": 0.2, "num_predict": max_tokens}, timeout=60, stream=True)
        r.raise_for_status()
        text = ""
        for line in r.iter_lines():
            if not line: continue
            try:
                obj = orjson.loads(line)
            except Exception:
                import json as _json
                obj = _json.loads(line)
            if "response" in obj:
                text += obj["response"]
        return text.strip()
    except Exception:
        return ""

def answer(question: str, hits: List[Dict], use_ollama: bool = False, ollama_model: str = "llama3.2:latest") -> str:
    contexts = [h["text"] for h in hits]
    if use_ollama:
        ctx = "\n\n".join([f"[{i+1}] {c}" for i,c in enumerate(contexts[:4])])
        prompt = f"You answer ONLY from context.\n\nContext:\n{ctx}\n\nQuestion: {question}\n\nReply concisely with [1],[2] citations."
        out = ollama_generate(prompt, model=ollama_model)
        if out.strip():
            return out
    return extractive_answer(question, contexts)
