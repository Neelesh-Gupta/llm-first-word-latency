"""Generates gemm-vs-gemv.excalidraw (prefill GEMM vs decode GEMV). Re-run after editing."""
import json
import random
from pathlib import Path

random.seed(7)
els = []
BLUE, ORANGE, GREY, TEAL = "#a5d8ff", "#ffd8a8", "#e9ecef", "#c3fae8"
TITLE, SUB, BODY = "#1e40af", "#3b82f6", "#374151"


def base(kind, x, y, w, h, **kw):
    e = {"id": f"{kind}-{len(els)}", "type": kind, "x": x, "y": y, "width": w, "height": h,
         "angle": 0, "strokeColor": kw.get("stroke", "#1e1e1e"),
         "backgroundColor": kw.get("fill", "transparent"), "fillStyle": "solid",
         "strokeWidth": kw.get("sw", 2), "strokeStyle": kw.get("style", "solid"), "roughness": 1,
         "opacity": kw.get("opacity", 100), "groupIds": [],
         "roundness": {"type": 3} if kind == "rectangle" else None,
         "seed": random.randint(1, 2**31 - 1), "version": 1, "isDeleted": False,
         "boundElements": None, "updated": 1, "link": None, "locked": False}
    els.append(e)
    return e


def rect(x, y, w, h, fill, **kw):
    return base("rectangle", x, y, w, h, fill=fill, **kw)


def text(cx, cy, s, fs=18, color=BODY, align="center"):
    lines = s.split("\n")
    w = max(len(l) for l in lines) * fs * 0.5
    h = len(lines) * fs * 1.25
    x = cx - w / 2 if align == "center" else cx
    e = base("text", x, cy - h / 2, w, h, stroke=color)
    e.update({"text": s, "fontSize": fs, "fontFamily": 5, "textAlign": align,
              "verticalAlign": "middle", "containerId": None, "originalText": s,
              "autoResize": True, "lineHeight": 1.25})
    return e


def arrow(x0, y0, x1, y1, color=SUB):
    e = base("arrow", x0, y0, x1 - x0, y1 - y0, stroke=color, sw=2)
    e.update({"points": [[0, 0], [x1 - x0, y1 - y0]], "startBinding": None, "endBinding": None,
              "startArrowhead": None, "endArrowhead": "arrow", "roundness": {"type": 2}})
    return e


# title + shared memory box
text(600, 45, "Same weights W, two very different workloads", 26, TITLE)
rect(420, 90, 360, 70, TEAL)
text(600, 125, "HBM: GPU memory", 22)

# panels
rect(60, 210, 520, 530, "#dbe4ff", opacity=30, sw=1)
rect(620, 210, 520, 530, "#e5dbff", opacity=30, sw=1)
text(320, 240, "Prefill: GEMM", 26, TITLE)
text(880, 240, "Decode: GEMV", 26, TITLE)

# ---- prefill: X (N x d) x W (d x d) = XW (N x d)
rect(90, 340, 120, 250, BLUE)
text(150, 465, "X\nN × d\n\nN = 4,000\nprompt\ntokens", 18)
text(232, 465, "×", 28)
rect(260, 390, 150, 150, GREY)
text(335, 465, "W\nd × d", 22)
text(437, 465, "=", 28)
rect(462, 340, 100, 250, BLUE)
text(512, 465, "XW\nN × d", 18)
arrow(540, 165, 345, 383)
text(190, 300, "W loaded once,\nreused for all N tokens", 18, SUB)
text(320, 640, "≈ N FLOPs per byte loaded", 22, TITLE)
text(320, 685, "compute-bound", 20, BODY)

# ---- decode: x_t (1 x d) x W (d x d) = x_t W (1 x d)
text(710, 420, "x_t: 1 × d\none new token", 18)
rect(650, 450, 120, 30, ORANGE)
text(792, 465, "×", 28)
rect(820, 390, 150, 150, GREY)
text(895, 465, "W\nd × d", 22)
text(997, 465, "=", 28)
text(1068, 420, "x_t W: 1 × d", 18)
rect(1020, 450, 100, 30, ORANGE)
arrow(660, 165, 885, 383)
text(1010, 300, "W loaded in full\nfor one token", 18, SUB)
text(880, 640, "≈ 1 FLOP per byte loaded", 22, TITLE)
text(880, 685, "memory-bound", 20, BODY)

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": els,
       "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"}, "files": {}}
Path(__file__).with_name("gemm-vs-gemv.excalidraw").write_text(json.dumps(doc, indent=1),
                                                                 encoding="utf-8")
print(f"wrote {len(els)} elements")
