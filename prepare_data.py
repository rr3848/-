# -*- coding: utf-8 -*-
"""
数据准备：把行星表面贴图映射成"圆盘"渲染图，模拟真实观测效果。
每张贴图生成多种随机朝向的球体图，再做亮度/噪声增强，构成训练集。
"""
import os, math, random
from PIL import Image, ImageEnhance

ROOT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(ROOT), "textures")
OUT = os.path.join(ROOT, "train")
SZ = 48                      # 输入图像尺寸
PER_CLASS = 90               # 每类训练样本数
CLASSES = [
    ("mercury", "2k_mercury.jpg"),
    ("venus", "2k_venus_surface.jpg"),
    ("earth", "2k_earth_daymap.jpg"),
    ("mars", "2k_mars.jpg"),
    ("jupiter", "2k_jupiter.jpg"),
    ("saturn", "2k_saturn.jpg"),
    ("uranus", "2k_uranus.jpg"),
    ("neptune", "2k_neptune.jpg"),
]

def render_sphere(tex, lon0, lat0, size=SZ):
    """球面贴图 -> 正射投影圆盘，lon0/lat0 为观察中心经纬度"""
    w, h = tex.size
    lo, la = math.radians(lon0), math.radians(lat0)
    out = Image.new("RGB", (size, size), (0, 0, 0))
    op = out.load()
    tp = tex.load()
    R = size / 2 - 1
    clat, slat = math.cos(la), math.sin(la)
    for y in range(size):
        ny = (y - size / 2 + .5) / R
        if abs(ny) > 1:
            continue
        for x in range(size):
            nx = (x - size / 2 + .5) / R
            d = nx * nx + ny * ny
            if d > 1:
                continue
            nz = math.sqrt(1 - d)
            # 旋转到观察坐标
            py = ny * clat + nz * slat
            pz = -ny * slat + nz * clat
            lon = math.atan2(nx, pz) + lo
            lat = math.asin(max(-1, min(1, py)))
            u = int((lon / (2 * math.pi) + .5) * w) % w
            v = int((.5 - lat / math.pi) * h)
            v = max(0, min(h - 1, v))
            r, g, b = tp[u, v]
            # 简易光照：左上亮、右下暗，增强球体立体感
            light = max(.18, nx * -.45 + ny * -.45 + nz * .75)
            op[x, y] = (min(255, int(r * light)), min(255, int(g * light)), min(255, int(b * light)))
    return out

def main():
    for ci, (name, fn) in enumerate(CLASSES):
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        tex = Image.open(os.path.join(TEX, fn)).convert("RGB")
        tex = tex.resize((512, 256))
        for k in range(PER_CLASS):
            lon0 = random.uniform(0, 360)
            lat0 = random.uniform(-40, 40)
            img = render_sphere(tex, lon0, lat0)
            # 亮度/对比度增强
            img = ImageEnhance.Brightness(img).enhance(random.uniform(.8, 1.2))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(.85, 1.15))
            img.save(os.path.join(d, "%03d.png" % k))
        print("生成", name, PER_CLASS, "张")
    print("数据准备完成，输出目录:", OUT)

if __name__ == "__main__":
    main()
