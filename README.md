# RT-DETRv2-S on BDD100K — single-image demo

Single-image inference for the RT-DETRv2-S (ResNet-18-vd) baseline used in our final report, fine-tuned on the shared BDD100K 10k subset (7,000 training images, 36 epochs). Validation mAP50-95 is 0.346 and test mAP50-95 is 0.282 with the shared COCO evaluator.

Input: one image. Output: bounding boxes, class names, and confidence scores, printed to the terminal and saved as JSON and an annotated image.

## 1. Install

```bash
git clone https://github.com/CharlotteLSY/rtdetr-bdd-demo.git
cd rtdetr-bdd-demo

# Official RT-DETR code (model definition). Must be cloned into ./RT-DETR
git clone https://github.com/lyuwenyu/RT-DETR.git
# Optional, for exact reproducibility (the version we tested):
# cd RT-DETR && git checkout df2a96c8c3a098567a1149bf0248da6efe6d495d && cd ..

pip install -r requirements.txt
```

A GPU is optional; the script runs on CPU.

## 2. Download the weights

Download `best.pth` from [v1.0 release](https://github.com/CharlotteLSY/rtdetr-bdd-demo/releases/download/v1.0/best.pth) and put it at:

```text
rtdetr-bdd-demo/weights/best.pth
```

This file is the full training checkpoint of the final-report model (epoch 35), about 323 MB. The script automatically uses its EMA weights.

## 3. Run

```bash
python infer.py --image path/to/image.jpg
```

Tested command and output (our own run, CPU):

```text
$ python infer.py --image bus.jpg
7 detections (score >= 0.5) in bus.jpg
  bus            0.924  [23.6, 233.4, 804.9, 730.8]
  person         0.923  [47.5, 395.9, 245.0, 905.5]
  person         0.923  [667.3, 388.5, 808.4, 879.8]
  person         0.900  [224.5, 403.1, 345.0, 854.4]
  person         0.899  [0.4, 556.7, 78.0, 872.9]
  traffic sign   0.589  [-0.1, 251.7, 33.1, 324.9]
  traffic sign   0.537  [427.2, 150.6, 531.6, 190.1]
Saved: outputs/bus_vis.jpg and bus_dets.json
```

Results are written to `outputs/`:

- `<name>_vis.jpg`: the image with boxes, class names, and scores
- `<name>_dets.json`: the detections, each with `category_id`, `category`, `score`, and `bbox_xyxy` (`[x1, y1, x2, y2]` in original-image pixels)

Options:

| Option | Default | Meaning |
|---|---|---|
| `--image` | (required) | input image |
| `--weights` | `weights/best.pth` | checkpoint path |
| `--score-thr` | `0.5` | only detections with score ≥ this value are output |
| `--out-dir` | `outputs/` | where results are saved |
| `--device` | `cuda` if available, else `cpu` | inference device |

## 4. Settings

- Model: RT-DETRv2-S, official implementation, config `configs/rtdetrv2_r18vd_bdd.yml` (inherits the official `rtdetrv2_r18vd_120e_coco.yml`)
- Preprocessing: the image is resized directly to 640 × 640 without preserving the aspect ratio, the same as in training and evaluation. Boxes are mapped back to the original image size.
- No NMS (RT-DETR is NMS-free). The model outputs the top 300 predictions per image; `--score-thr` only filters them for display.
- Classes (dataset `category_id`): 1 person, 2 rider, 3 car, 4 truck, 5 bus, 6 train, 7 motor, 8 bike, 9 traffic light, 10 traffic sign. The model has 11 outputs; index 0 is unused and never reported.

Note: for the mAP results in the report, predictions were exported **without** a score threshold (all 300 per image). The 0.5 threshold here is only for a readable demo, so the demo output is not used for evaluation.

## Files

```text
infer.py                       single-image inference
configs/rtdetrv2_r18vd_bdd.yml model config
requirements.txt
```
