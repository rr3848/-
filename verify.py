# -*- coding: utf-8 -*-
"""独立验证：对每张测试图推理，输出概率，供与 JS 端对比。"""
import os, json, math
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
W = json.load(open(os.path.join(ROOT, "weights.json")))
CLASSES = W["classes"]

def relu(x): return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()

def conv(x, w, b, CO, k):
    N, C, H, Wd = x.shape; oh = H-k+1; ow = Wd-k+1
    out = np.zeros((N, CO, oh, ow), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            for c in range(CO):
                out[:, c] += (w[c, :, i, j].reshape(1,C,1,1) * x[:, :, i:i+oh, j:j+ow]).sum(axis=1)
    return relu(out + b[None,:,None,None])

def pool(x, s=2):
    N,C,H,Wd = x.shape; oh,ow = H//s, Wd//s
    o = x[:,:,:oh*s,:ow*s].reshape(N,C,oh,s,ow,s)
    return o.max(axis=5).max(axis=3)

def predict(path):
    im = Image.open(path).convert("RGB").resize((48,48))
    a = np.asarray(im, dtype=np.float32)/255.0
    a = (a-0.5)/0.5
    x = a.transpose(2,0,1)[None,...]
    w1,b1 = np.array(W["c1w"]),np.array(W["c1b"])
    w2,b2 = np.array(W["c2w"]),np.array(W["c2b"])
    f1w,f1b = np.array(W["f1w"]),np.array(W["f1b"])
    f2w,f2b = np.array(W["f2w"]),np.array(W["f2b"])
    o = pool(conv(x, w1, b1, 8, 3))
    o = pool(conv(o, w2, b2, 16, 3))
    h = relu(o.reshape(len(o),-1) @ f1w.T + f1b)
    p = softmax(h @ f2w.T + f2b)[0]
    return p

if __name__ == "__main__":
    test_dir = os.path.join(ROOT, "train")
    out = {}
    for c in CLASSES:
        folder = os.path.join(test_dir, c)
        files = sorted(os.listdir(folder))[-3:]  # 用最后3张（训练时也见过，但验证一致性足够）
        for fn in files:
            p = predict(os.path.join(folder, fn))
            key = c + "/" + fn
            out[key] = [round(float(v),4) for v in p]
    json.dump(out, open(os.path.join(ROOT, "verify_py.json"), "w"))
    # 打印每类第一张的 Top1
    for c in CLASSES:
        k = c + "/" + sorted(os.listdir(os.path.join(test_dir,c)))[-3]
        p = out[k]
        top = CLASSES[int(np.argmax(p))]
        print("%-8s -> %-8s %.1f%%" % (c, top, max(p)*100))
