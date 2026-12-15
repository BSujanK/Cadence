"""Run locally on a Kaggle student checkpoint: export fp32 ONNX, try three int8 schemes, compare to torch on validation.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

src, out, valid = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(src).eval()
pairs = json.loads(Path(valid).read_text(encoding="utf8"))["pairs"]
d = tok("A premise.", "A hypothesis.", return_tensors="pt")
torch.onnx.export(model, (d["input_ids"], d["attention_mask"]), out + "/model.onnx",
                  input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={k: {0: "batch", 1: "seq"} for k in ["input_ids", "attention_mask", "logits"]},
                  opset_version=17, dynamo=False)
quantize_dynamic(out + "/model.onnx", out + "/q_default.onnx", weight_type=QuantType.QInt8)
quantize_dynamic(out + "/model.onnx", out + "/q_perchannel.onnx", weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
quantize_dynamic(out + "/model.onnx", out + "/q_matmul.onnx", weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
with torch.no_grad():
    ref = np.vstack([model(**{k: v for k, v in tok(p, h, return_tensors="pt").items() if k != "token_type_ids"}).logits.softmax(-1).numpy() for p, h, _ in pairs])
for f in ("model", "q_default", "q_perchannel", "q_matmul"):
    s = ort.InferenceSession(f"{out}/{f}.onnx", providers=["CPUExecutionProvider"])
    got = []
    for p, h, _ in pairs:
        e = tok(p, h, return_tensors="np")
        z = s.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0][0]
        z = np.exp(z - z.max()); got.append(z / z.sum())
    got = np.array(got)
    print(f, "MB", round(os.path.getsize(f"{out}/{f}.onnx") / 2**20), "argmax agree", round(float((got.argmax(1) == ref.argmax(1)).mean()), 3), "max |dp|", round(float(np.abs(got - ref).max()), 3))
