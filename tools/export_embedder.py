import os, argparse
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType

def main(hf_model: str, out_dir: str, quant: str = "int8", opset: int = 17):
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(hf_model, use_fast=True)
    tok.save_pretrained(out_dir)
    model = ORTModelForFeatureExtraction.from_pretrained(
        hf_model, export=True, provider="CPUExecutionProvider", file_name="model.onnx", opset=opset
    )
    model.save_pretrained(out_dir)
    onnx_path = os.path.join(out_dir, "model.onnx")
    if quant.lower() in {"int8","dynamic"}:
        qpath = os.path.join(out_dir, "model.int8.onnx")
        quantize_dynamic(onnx_path, qpath, weight_type=QuantType.QInt8)
        os.replace(qpath, onnx_path)
    print("[OK] Exported to", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--quant", choices=["none","int8","dynamic"], default="int8")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    main(args.hf_model, args.out_dir, args.quant, args.opset)
