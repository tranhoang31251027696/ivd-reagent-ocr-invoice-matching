# Reproducing the text-blurred image derivatives

The paper's OCR results were obtained from the original 275 JPEG photographs. The planned Zenodo archive contains text-blurred PNG derivatives, so optical inference on those PNGs is a different input condition. The frozen OCR predictions in the main GitHub package support numerical replay of the paper.

The released PNGs can be rendered exactly from original JPEGs, `ground_truth_tokens_renamed.json`, and the 275 cached detector JSON files in `DETECTION_POLYGONS/`:

```bash
python render_cached_text_blur.py --input-dir ORIGINAL_JPEGS --reference-json ground_truth_tokens_renamed.json --subset-manifest author_gt_50_manifest.json --output-dir OUTPUT
```

`generate_text_blurred_images.py` reruns the two PaddleOCR text detectors and EasyOCR CRAFT before rendering. It accepts the same paths and optional `--v5-model-dir` and `--v4-model-dir` arguments. Model or library changes can alter the detected polygons; use the cached renderer for exact output reproduction. Both scripts accept `--ids IMG_12.jpg` for a one-image smoke test.

The blur uses PP-OCRv5 mobile detection (threshold 0.20, box threshold 0.25), PP-OCRv4 mobile detection (0.15, 0.20), and EasyOCR CRAFT at 800-pixel width. Detected regions are merged, expanded with a 7 × 7 ellipse, and blurred with Gaussian sigma 28. Reference-annotation polygons are excluded and verified pixel-identical to the original. `manual_text_corrections.json` records three extra text regions on `IMG_12.jpg`. Automatic detectors can miss text. QR/Data Matrix symbols may remain legible.

Recorded local versions: Python 3.11, PaddleOCR 3.3.3, PaddlePaddle 3.2.0, EasyOCR 1.7.2, OpenCV 4.10.0, NumPy 1.26.4, PyTorch 2.2.2+cpu. The cached renderer only requires OpenCV and NumPy.

Recorded model-weight SHA-256:

| Model | SHA-256 |
| --- | --- |
| PP-OCRv5_mobile_det `inference.pdiparams` | `afa1820cb16c1fd0dad589d0f8b389139061c1ef6d68019685fd07be997dda5b` |
| PP-OCRv4_mobile_det `inference.pdiparams` | `54a85087b4d31fa3ea4e4aba100169a1ec3e3274cd3352b9068b3cfccba7829` |
| EasyOCR `craft_mlt_25k.pth` | `4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17` |

The model-weight files are not bundled here. The original JPEGs are required to regenerate PNGs and are not part of the planned Zenodo image release.
