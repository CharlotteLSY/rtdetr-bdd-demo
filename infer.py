"""Single-image inference for RT-DETRv2-S trained on BDD100K.

Example:
    python infer.py --image demo.jpg --weights weights/best.pth
"""
import argparse
import json
import os
import sys

import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
RTDETR_DIR = os.path.join(ROOT, "RT-DETR", "rtdetrv2_pytorch")
if not os.path.isdir(RTDETR_DIR):
    sys.exit(f"Official RT-DETR code not found at {RTDETR_DIR}. "
             "Run: git clone https://github.com/lyuwenyu/RT-DETR.git")
sys.path.insert(0, RTDETR_DIR)
from src.core import YAMLConfig


CLASS_NAMES = {1: "person", 2: "rider", 3: "car", 4: "truck", 5: "bus",
               6: "train", 7: "motor", 8: "bike", 9: "traffic light", 10: "traffic sign"}
COLORS = {1: "#e6194b", 2: "#f58231", 3: "#3cb44b", 4: "#4363d8", 5: "#911eb4",
          6: "#42d4f4", 7: "#f032e6", 8: "#bfef45", 9: "#ffe119", 10: "#469990"}
INPUT_SIZE = 640


def load_model(config, weights, device):
    cfg = YAMLConfig(config)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    if "ema" in ckpt:                      
        state = ckpt["ema"]["module"]
    else:                                  
        state = ckpt["model"]
    model = cfg.model
    model.load_state_dict(state)
    model = model.deploy().to(device).eval()
    post = cfg.postprocessor.deploy().to(device).eval()
    return model, post


@torch.no_grad()
def predict(model, post, image, device):
    w, h = image.size
    x = T.Compose([T.Resize((INPUT_SIZE, INPUT_SIZE)), T.ToTensor()])(image)[None].to(device)
    orig_size = torch.tensor([[w, h]], device=device)
    labels, boxes, scores = post(model(x), orig_size)
    return labels[0].cpu(), boxes[0].cpu(), scores[0].cpu()


def main():
    ap = argparse.ArgumentParser(description="RT-DETRv2-S BDD100K single-image inference")
    ap.add_argument("--image", required=True, help="input JPG")
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "best.pth"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "rtdetrv2_r18vd_bdd.yml"))
    ap.add_argument("--score-thr", type=float, default=0.5, help="confidence threshold for output")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    model, post = load_model(a.config, a.weights, a.device)
    image = Image.open(a.image).convert("RGB")
    labels, boxes, scores = predict(model, post, image, a.device)

    dets = []
    for lab, box, sc in zip(labels.tolist(), boxes.tolist(), scores.tolist()):
        if sc < a.score_thr or int(lab) not in CLASS_NAMES:
            continue
        x1, y1, x2, y2 = [round(v, 1) for v in box]
        dets.append({"category_id": int(lab), "category": CLASS_NAMES[int(lab)],
                     "score": round(sc, 4), "bbox_xyxy": [x1, y1, x2, y2]})
    dets.sort(key=lambda d: -d["score"])

    # Print results
    print(f"{len(dets)} detections (score >= {a.score_thr}) in {a.image}")
    for d in dets:
        print(f"  {d['category']:14s} {d['score']:.3f}  {d['bbox_xyxy']}")

    # Save JSON and visualization
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.image))[0]
    with open(os.path.join(a.out_dir, f"{stem}_dets.json"), "w") as f:
        json.dump({"image": a.image, "score_thr": a.score_thr, "detections": dets}, f, indent=2)
    draw = ImageDraw.Draw(image)
    W, H = image.size
    lw = max(2, round(max(W, H) / 640))
    try:
        font = ImageFont.load_default(size=max(12, round(max(W, H) / 70)))
    except TypeError:                       
        font = ImageFont.load_default()
    for d in dets:
        c = COLORS[d["category_id"]]
        x1, y1, x2, y2 = d["bbox_xyxy"]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
        draw.rectangle([x1, y1, x2, y2], outline=c, width=lw)
        text = f"{d['category']} {d['score']:.2f}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 4 if y1 - th - 4 >= 0 else y1
        draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 4], fill=c)
        draw.text((x1 + 2, ty + 2 - tb[1]), text, fill="black", font=font)
    vis_path = os.path.join(a.out_dir, f"{stem}_vis.jpg")
    image.save(vis_path)
    print(f"Saved: {vis_path} and {stem}_dets.json")


if __name__ == "__main__":
    main()
