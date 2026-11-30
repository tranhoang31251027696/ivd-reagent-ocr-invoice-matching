"""Generate the released text-blurred derivatives from the original 275 JPEGs.

Example:
python generate_text_blurred_images.py --input-dir ORIGINAL_JPEGS \
  --reference-json ground_truth_tokens_renamed.json \
  --subset-manifest author_gt_50_manifest.json --output-dir RELEASE

The original JPEGs are required input and are not bundled with the public PNGs.
"""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import easyocr
import numpy as np
from paddleocr import TextDetection


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def numeric_key(name):
    return int(Path(name).stem.split("_")[1])


def boxes_at_original_size(reader, image):
    height, width = image.shape[:2]
    small_width = 800
    small_height = round(height * small_width / width)
    small = cv2.resize(image, (small_width, small_height))
    horizontal, free = reader.detect(small)
    sx, sy = width / small_width, height / small_height
    boxes = [[int(round(v * (sx if i < 2 else sy))) for i, v in enumerate(box)] for box in horizontal[0]]
    polys = [[[int(round(pt[0] * sx)), int(round(pt[1] * sy))] for pt in poly] for poly in free[0]]
    return boxes, polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--reference-json", type=Path, required=True)
    ap.add_argument("--subset-manifest", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--manual-corrections", type=Path, default=Path(__file__).with_name("manual_text_corrections.json"))
    ap.add_argument("--v5-model-dir", type=Path)
    ap.add_argument("--v4-model-dir", type=Path)
    ap.add_argument("--ids", nargs="*", help="Optional source filenames for a smoke test")
    args = ap.parse_args()

    labels = json.loads(args.reference_json.read_text(encoding="utf-8"))
    corrections = json.loads(args.manual_corrections.read_text(encoding="utf-8")) if args.manual_corrections.exists() else {}
    ids = sorted(args.ids or list(labels), key=numeric_key)
    assert set(ids) <= set(labels)
    all_dir = args.output_dir / "TEXT_ONLY_BLUR_275"
    subset_dir = args.output_dir / "TEXT_ONLY_BLUR_RANDOM_50"
    polygons_dir = args.output_dir / "DETECTION_POLYGONS"
    for folder in (all_dir, polygons_dir):
        folder.mkdir(parents=True, exist_ok=True)

    opts_v5 = {"model_name": "PP-OCRv5_mobile_det", "limit_side_len": 1536, "limit_type": "max", "thresh": 0.2, "box_thresh": 0.25}
    opts_v4 = {"model_name": "PP-OCRv4_mobile_det", "limit_side_len": 1536, "limit_type": "max", "thresh": 0.15, "box_thresh": 0.2}
    if args.v5_model_dir:
        opts_v5["model_dir"] = str(args.v5_model_dir)
    if args.v4_model_dir:
        opts_v4["model_dir"] = str(args.v4_model_dir)
    models = {"v5_mobile": TextDetection(**opts_v5), "v4_mobile": TextDetection(**opts_v4)}
    reader = easyocr.Reader(["en"], gpu=False, download_enabled=False)
    rows = []
    for index, image_id in enumerate(ids, 1):
        source = args.input_dir / image_id
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read {source}")
        height, width = image.shape[:2]
        protected = np.zeros((height, width), np.uint8)
        ref_polys = []
        for entry in labels[image_id]:
            poly = np.asarray(entry["box"], np.int32).reshape(-1, 2)
            if len(poly) < 3 or np.any(poly[:, 0] < 0) or np.any(poly[:, 0] >= width) or np.any(poly[:, 1] < 0) or np.any(poly[:, 1] >= height):
                raise ValueError(f"Invalid reference polygon in {image_id}")
            ref_polys.append(poly)
        cv2.fillPoly(protected, ref_polys, 255)
        detections = {}
        for name, model in models.items():
            result = list(model.predict(str(source)))
            assert len(result) == 1
            detections[name] = result[0].json["res"]["dt_polys"]
        easy_boxes, easy_polys = boxes_at_original_size(reader, image)
        (polygons_dir / f"{Path(image_id).stem}.json").write_text(
            json.dumps({"image_id": image_id, "detectors": detections,
                        "easyocr_horizontal": easy_boxes, "easyocr_free": easy_polys}, ensure_ascii=False),
            encoding="utf-8",
        )
        mask = np.zeros((height, width), np.uint8)
        paddle_polys = [np.asarray(poly, np.int32) for group in detections.values() for poly in group]
        if paddle_polys:
            cv2.fillPoly(mask, paddle_polys, 255)
        for x1, x2, y1, y2 in easy_boxes:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        if easy_polys:
            cv2.fillPoly(mask, [np.asarray(poly, np.int32) for poly in easy_polys], 255)
        for x1, y1, x2, y2 in corrections.get(image_id, []):
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            cv2.rectangle(mask, (x1, y1), (x2 - 1, y2 - 1), 255, -1)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        mask[protected == 255] = 0
        alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.2).astype(np.float32) / 255.0
        alpha[protected == 255] = 0
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=28, sigmaY=28)
        output = np.clip(image * (1 - alpha[:, :, None]) + blurred * alpha[:, :, None], 0, 255).astype(np.uint8)
        assert np.array_equal(output[protected == 255], image[protected == 255])
        target = all_dir / f"{Path(image_id).stem}.png"
        assert cv2.imwrite(str(target), output)
        stored = cv2.imread(str(target), cv2.IMREAD_COLOR)
        assert np.array_equal(stored[protected == 255], image[protected == 255])
        rows.append({"image_id": image_id, "source_sha256": sha256(source), "output_sha256": sha256(target),
                     "protected_polygons": len(ref_polys), "v5_boxes": len(detections["v5_mobile"]),
                     "v4_boxes": len(detections["v4_mobile"]), "easy_horizontal": len(easy_boxes),
                     "easy_free": len(easy_polys), "altered_fraction": round(float(np.mean(alpha > 0)), 6)})
        print(f"{index}/{len(ids)} {image_id}", flush=True)
    with (args.output_dir / "blur_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.subset_manifest and not args.ids:
        subset = json.loads(args.subset_manifest.read_text(encoding="utf-8"))["images"]
        assert len(subset) == 50 and set(subset) <= set(labels)
        subset_dir.mkdir(exist_ok=True)
        for image_id in subset:
            stem = Path(image_id).stem + ".png"
            shutil.copy2(all_dir / stem, subset_dir / stem)
            assert sha256(all_dir / stem) == sha256(subset_dir / stem)


if __name__ == "__main__":
    main()
