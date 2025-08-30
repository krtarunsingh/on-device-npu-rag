import onnxruntime as ort
from rich import print as rprint

def pick_providers(prefer_qnn: bool = True, prefer_dml: bool = True):
    available = ort.get_available_providers()
    order = []
    if prefer_qnn and "QNNExecutionProvider" in available:
        order.append("QNNExecutionProvider")
    if prefer_dml and "DmlExecutionProvider" in available:
        order.append("DmlExecutionProvider")
    if "CPUExecutionProvider" in available:
        order.append("CPUExecutionProvider")
    if not order:
        order = available
    rprint(f"[bold cyan]ONNX EP available:[/bold cyan] {available} | [bold green]using:[/bold green] {order}")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return order, so
