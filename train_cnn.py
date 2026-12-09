# -*- coding: utf-8 -*-
"""
从零手写 CNN（仅用 numpy），识别 8 类行星。
网络结构：Input(48x48x3) -> Conv(8,3x3,relu) -> MaxPool2 -> Conv(16,3x3,relu) -> MaxPool2 -> Flatten -> FC(64,relu) -> FC(8,softmax)
反向传播全部手写，SGD + momentum 训练。
导出权重为 weights.json 供浏览器纯 JS 推理。
"""
import os, json, random, math
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(ROOT, "train")
CLASSES = ["mercury","venus","earth","mars","jupiter","saturn","uranus","neptune"]
CN_NAMES = ["水星","金星","地球","火星","木星","土星","天王星","海王星"]
SZ = 48

def relu(x): return np.maximum(0, x)
def relu_d(x): return (x > 0).astype(np.float32)
def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

class Conv:
    def __init__(self, cin, cout, k=3):
        scale = math.sqrt(2.0 / (cin * k * k))
        self.w = (np.random.randn(cout, cin, k, k) * scale).astype(np.float32)
        self.b = np.zeros(cout, dtype=np.float32)
        self.vw = np.zeros_like(self.w); self.vb = np.zeros_like(self.b)
    def forward(self, x):
        self.x = x  # (N,C,H,W)
        N, C, H, W = x.shape
        CO, Cw, _, k = self.w.shape
        oh, ow = H - k + 1, W - k + 1
        out = np.zeros((N, CO, oh, ow), dtype=np.float32)  # CO=输出通道
        for i in range(k):
            for j in range(k):
                for c in range(CO):
                    wslice = self.w[c, :, i, j].reshape(1, C, 1, 1)
                    out[:, c] += (wslice * x[:, :, i:i+oh, j:j+ow]).sum(axis=1)
        out += self.b[None, :, None, None]
        return out
    def backward(self, dout, lr, mom):
        dout = dout * relu_d(self.out)
        N, CO, oh, ow = dout.shape
        _, C, H, W = self.x.shape
        k = self.w.shape[2]
        dw = np.zeros_like(self.w); db = dout.sum(axis=(0, 2, 3))
        dx = np.zeros_like(self.x)
        for i in range(k):
            for j in range(k):
                for c in range(CO):
                    dw[c, :, i, j] = np.einsum('nhw,nchw->c', dout[:, c], self.x[:, :, i:i+oh, j:j+ow])
                    for ch in range(C):
                        dx[:, ch, i:i+oh, j:j+ow] += self.w[c, ch, i, j] * dout[:, c]
        self.vw = mom * self.vw - lr * dw / N
        self.vb = mom * self.vb - lr * db / N
        self.w += self.vw; self.b += self.vb
        return dx
    def forward_store(self, x):
        self.out = self.forward(x)
        return relu(self.out)

class Pool:
    def __init__(self, s=2): self.s = s
    def forward(self, x):
        self.x = x
        N, C, H, W = x.shape
        oh, ow = H // self.s, W // self.s
        out = x[:, :, :oh*self.s, :ow*self.s].reshape(N, C, oh, self.s, ow, self.s)
        return out.max(axis=5).max(axis=3)
    def backward(self, dout):
        N, C, H, W = self.x.shape
        oh, ow = dout.shape[2], dout.shape[3]
        dx = np.zeros_like(self.x)
        xc = self.x[:, :, :oh*self.s, :ow*self.s].reshape(N, C, oh, self.s, ow, self.s)
        m = xc.max(axis=5).max(axis=3)
        mask = (xc == m[:, :, :, None, :, None])
        d_resh = dout[:, :, :, None, :, None] * mask
        dx[:, :, :oh*self.s, :ow*self.s] = d_resh.reshape(N, C, oh*self.s, ow*self.s)
        return dx

class FC:
    def __init__(self, nin, nout):
        self.w = (np.random.randn(nout, nin) * math.sqrt(2.0/nin)).astype(np.float32)
        self.b = np.zeros(nout, dtype=np.float32)
        self.vw = np.zeros_like(self.w); self.vb = np.zeros_like(self.b)
    def forward(self, x):
        self.x = x
        self.out = x @ self.w.T + self.b
        return self.out
    def backward(self, dout, lr, mom):
        dw = dout.T @ self.x; db = dout.sum(axis=0)
        dx = dout @ self.w
        self.vw = mom * self.vw - lr * dw / dout.shape[0]
        self.vb = mom * self.vb - lr * db / dout.shape[0]
        self.w += self.vw; self.b += self.vb
        return dx

def load_data():
    X, Y = [], []
    for ci, c in enumerate(CLASSES):
        folder = os.path.join(TRAIN, c)
        for fn in os.listdir(folder):
            im = Image.open(os.path.join(folder, fn)).convert("RGB").resize((SZ, SZ))
            a = np.asarray(im, dtype=np.float32) / 255.0
            a = (a - 0.5) / 0.5
            X.append(a.transpose(2, 0, 1))
            y = np.zeros(len(CLASSES), dtype=np.float32); y[ci] = 1
            Y.append(y)
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

def main():
    random.seed(42); np.random.seed(42)
    X, Y = load_data()
    print("训练集:", X.shape, Y.shape)
    # 打乱
    idx = np.random.permutation(len(X)); X, Y = X[idx], Y[idx]
    Xtr, Ytr = X[:640], Y[:640]
    Xva, Yva = X[640:], Y[640:]
    print("训练/验证:", len(Xtr), len(Xva))

    c1 = Conv(3, 8, 3); p1 = Pool(2)
    c2 = Conv(8, 16, 3); p2 = Pool(2)
    f1 = FC(16*10*10, 64); f2 = FC(64, 8)

    def forward(x, train=False):
        o = c1.forward_store(x) if train else relu(c1.forward(x))
        o = p1.forward(o)
        o = c2.forward_store(o) if train else relu(c2.forward(o))
        o = p2.forward(o)
        o = o.reshape(len(o), -1)
        h = relu(f1.forward(o))
        return softmax(f2.forward(h))

    lr, mom, bs, ep = 0.008, 0.9, 32, 22
    best = 0
    for e in range(ep):
        losses = []
        for s in range(0, len(Xtr), bs):
            xb, yb = Xtr[s:s+bs], Ytr[s:s+bs]
            p = forward(xb, train=True)
            loss = -np.sum(yb * np.log(p + 1e-8)) / len(xb)
            losses.append(loss)
            # 反向
            d = (p - yb) / len(xb)
            d = f2.backward(d, lr, mom)
            d = d * (f1.out > 0)
            d = f1.backward(d, lr, mom)
            d = d.reshape(xb.shape[0], 16, 10, 10)
            d = p2.backward(d)
            d = c2.backward(d, lr, mom)
            d = p1.backward(d)
            d = c1.backward(d, lr, mom)
        pv = forward(Xva)
        acc = (pv.argmax(1) == Yva.argmax(1)).mean()
        ptr = forward(Xtr)
        acc_tr = (ptr.argmax(1) == Ytr.argmax(1)).mean()
        print("轮 %2d  损失 %.4f  训练 %.1f%%  验证 %.1f%%" % (e+1, np.mean(losses), acc_tr*100, acc*100))
        if acc > best:
            best = acc
            weights = {
                "classes": CLASSES, "cn": CN_NAMES, "sz": SZ,
                "c1w": np.asarray(c1.w).flatten().tolist(), "c1b": c1.b.tolist(),
                "c2w": np.asarray(c2.w).flatten().tolist(), "c2b": c2.b.tolist(),
                "f1w": np.asarray(f1.w).flatten().tolist(), "f1b": f1.b.tolist(),
                "f2w": np.asarray(f2.w).flatten().tolist(), "f2b": f2.b.tolist(),
                "val_acc": float(acc), "epoch": e+1
            }
            with open(os.path.join(ROOT, "weights.json"), "w") as f:
                json.dump(weights, f, separators=(",", ":"))
    print("最佳验证准确率: %.1f%%" % (best*100))
    print("权重已导出 weights.json")

if __name__ == "__main__":
    main()
