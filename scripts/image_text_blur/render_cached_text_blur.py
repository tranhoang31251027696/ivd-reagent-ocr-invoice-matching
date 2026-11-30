"""Deterministically render the released PNGs from archived detector polygons."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def numeric_key(name):
    return int(Path(name).stem.split("_")[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--reference-json", type=Path, required=True)
    ap.add_argument("--polygon-dir", type=Path, default=Path(__file__).with_name("DETECTION_POLYGONS"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--subset-manifest", type=Path)
    ap.add_argument("--manual-corrections", type=Path, default=Path(__file__).with_name("manual_text_corrections.json"))
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()
    labels = json.loads(args.reference_json.read_text(encoding="utf-8"))
    corrections = json.loads(args.manual_corrections.read_text(encoding="utf-8"))
    ids = sorted(args.ids or list(labels), key=numeric_key)
    assert set(ids) <= set(labels)
    target_dir = args.output_dir / "TEXT_ONLY_BLUR_275"
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, image_id in enumerate(ids, 1):
        source = args.input_dir / image_id
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        assert image is not None
        height, width = image.shape[:2]
        record = json.loads((args.polygon_dir / f"{Path(image_id).stem}.json").read_text(encoding="utf-8"))
        assert record["image_id"] == image_id
        protected = np.zeros((height, width), np.uint8)
        ref_polys = [np.asarray(x["box"], np.int32).reshape(-1, 2) for x in labels[image_id]]
        cv2.fillPoly(protected, ref_polys, 255)
        mask = np.zeros((height, width), np.uint8)
        paddle_polys = [np.asarray(poly, np.int32) for group in record["detectors"].values() for poly in group]
        if paddle_polys:
            cv2.fillPoly(mask, paddle_polys, 255)
        for x1, x2, y1, y2 in record["easyocr_horizontal"]:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        if record["easyocr_free"]:
            cv2.fillPoly(mask, [np.asarray(poly, np.int32) for poly in record["easyocr_free"]], 255)
        for x1, y1, x2, y2 in corrections.get(image_id, []):
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            cv2.rectangle(mask, (x1, y1), (x2 - 1, y2 - 1), 255, -1)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        mask[protected == 255] = 0
        alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.2).astype(np.float32) / 255
        alpha[protected == 255] = 0
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=28, sigmaY=28)
        output = np.clip(image * (1 - alpha[:, :, None]) + blurred * alpha[:, :, None], 0, 255).astype(np.uint8)
        assert np.array_equal(output[protected == 255], image[protected == 255])
        target = target_dir / f"{Path(image_id).stem}.png"
        assert cv2.imwrite(str(target), output)
        check = cv2.imread(str(target), cv2.IMREAD_COLOR)
        assert np.array_equal(check[protected == 255], image[protected == 255])
        manifest.append({"image_id": image_id, "source_sha256": sha(source), "output_sha256": sha(target),
                         "protected_polygons": len(ref_polys), "altered_fraction": round(float(np.mean(alpha > 0)), 6)})
        print(f"{index}/{len(ids)} {image_id}", flush=True)
    with (args.output_dir / "cached_blur_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    if args.subset_manifest and not args.ids:
        subset = json.loads(args.subset_manifest.read_text(encoding="utf-8"))["images"]
        assert len(subset) == 50 and set(subset) <= set(labels)
        subset_dir = args.output_dir / "TEXT_ONLY_BLUR_RANDOM_50"
        subset_dir.mkdir(exist_ok=True)
        for image_id in subset:
            stem = Path(image_id).stem + ".png"
            shutil.copy2(target_dir / stem, subset_dir / stem)
            assert sha(target_dir / stem) == sha(subset_dir / stem)


if __name__ == "__main__":
    main()
