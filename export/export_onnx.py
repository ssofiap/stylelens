"""Export the CLIP image encoder to ONNX and check it against PyTorch.

python -m export.export_onnx                                   # v1 defaults
python -m export.export_onnx --pretrained openai --out export/v2/clip_vitb32_openai_image.onnx
"""

import argparse
import os

import numpy as np
import onnxruntime as ort
import open_clip
import pandas as pd
import torch
from PIL import Image

from common.model_config import CLIP_ARCH, CLIP_PRETRAINED
from common.preprocess import preprocess

p = argparse.ArgumentParser()
p.add_argument("--arch", default=CLIP_ARCH)
p.add_argument("--pretrained", default=CLIP_PRETRAINED)
p.add_argument("--out", default="export/clip_vitb32_image.onnx")
p.add_argument("--catalog", default="data/catalog.csv", help="first image is used for parity")
a = p.parse_args()

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
model, _, ref_preprocess = open_clip.create_model_and_transforms(a.arch, pretrained=a.pretrained)
visual = model.visual.eval()  # image encoder only

torch.onnx.export(
    visual,
    torch.randn(1, 3, 224, 224),
    a.out,
    input_names=["image"],
    output_names=["embedding"],
    dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
    opset_version=17,
    dynamo=False,
)
print(f"exported {a.arch}/{a.pretrained} -> {a.out}")

# The API uses common.preprocess, not open_clip's transforms: they must agree for these weights.
img = Image.open(pd.read_csv(a.catalog)["path"].iloc[0].replace("\\", "/")).convert("RGB")
ref, ours = ref_preprocess(img).numpy(), preprocess(img)
print("preprocess max abs diff:", np.abs(ref - ours).max())

with torch.no_grad():
    t = visual(torch.from_numpy(ours)[None]).numpy()
sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
o = sess.run(None, {"image": ours[None]})[0]
print("onnx vs torch max abs diff:", np.abs(t - o).max())
