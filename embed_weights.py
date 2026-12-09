# -*- coding: utf-8 -*-
"""把 weights.json + 推理引擎打包成 model.js，供网页离线加载。"""
import os, json

ROOT = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(ROOT)

weights = open(os.path.join(ROOT, "weights.json"), encoding="utf-8").read()
engine = open(os.path.join(ROOT, "inference_template.js"), encoding="utf-8").read()

out = "window.CNN_MODEL=" + weights + ";\n" + engine
path = os.path.join(SITE, "model.js")
open(path, "w", encoding="utf-8").write(out)
print("model.js 生成:", os.path.getsize(path), "bytes")
d = json.loads(weights)
print("验证准确率: %.1f%%" % (d["val_acc"] * 100), "轮数:", d["epoch"])
