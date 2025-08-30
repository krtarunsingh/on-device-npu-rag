# On-Device AI — NPU-First RAG Demo (Windows Copilot+ PCs & Mobile Notes)

**Offline, private, fast**:
- ONNX Runtime embeddings (DirectML/QNN/CPU)
- FAISS + BM25 hybrid retrieval
- Gradio UI
- Optional local generation via Ollama
- Export + INT8 quantization with Optimum/ORT

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Copilot+: pip uninstall -y onnxruntime && pip install onnxruntime-directml==1.18.0

python tools/export_embedder.py --hf_model sentence-transformers/all-MiniLM-L6-v2   --out_dir ./models/miniLM-onnx --quant int8

python index_notes.py --notes_dir ./data/notes   --embedder_dir ./models/miniLM-onnx --index_dir ./storage

python app.py --embedder_dir ./models/miniLM-onnx --index_dir ./storage   --ollama_model llama3.2:latest
```
