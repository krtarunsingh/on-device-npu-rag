import argparse, gradio as gr
from embedder_onnx import ORTEmbedder
from retriever import load_index, hybrid_search
from answerer import answer

def init(embedder_dir, index_dir, ollama_model):
    emb = ORTEmbedder(embedder_dir)
    index, meta, bm25, texts = load_index(index_dir)
    return (emb, index, meta, bm25, texts, ollama_model)

def ask(query, k, use_ollama, state):
    emb, index, meta, bm25, texts, ollama_model = state
    if not query.strip():
        return "Type a question.", ""
    qv = emb.encode([query])
    hits = hybrid_search(query, qv, index, meta, bm25, texts, top_k=int(k))
    ans = answer(query, hits, use_ollama=bool(use_ollama), ollama_model=(ollama_model or "llama3.2:latest"))
    cites = "\n".join([f"[{i+1}] {h['path']}" for i,h in enumerate(hits)])
    return ans, cites

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder_dir", required=True)
    ap.add_argument("--index_dir", default="./storage")
    ap.add_argument("--ollama_model", default=None)
    args = ap.parse_args()
    state = init(args.embedder_dir, args.index_dir, args.ollama_model)

    with gr.Blocks(title="On-Device NPU RAG") as demo:
        gr.Markdown("## 🔒 On-Device Notes Q&A (ONNX + FAISS)")
        q = gr.Textbox(label="Question", placeholder="e.g., summarize notes about 'Edge AI'")
        k = gr.Slider(3, 12, value=6, step=1, label="Top K")
        use_ollama = gr.Checkbox(label="Use local LLM via Ollama", value=False)
        btn = gr.Button("Search")
        ans = gr.Markdown()
        refs = gr.Markdown()
        btn.click(lambda query, k, u: ask(query, k, u, state), inputs=[q,k,use_ollama], outputs=[ans, refs])
    demo.launch()
