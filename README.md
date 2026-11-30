# Retrospective OCR Evaluation and Invoice Content Matching for IVD Reagent Packaging

Local reproducibility package for a manuscript under revision at *Discover Computing*.

**Authors:** Thien Bao Nguyen; Bao Tran Hoang; Cong Thuy Man Hoang. The first two authors are affiliated with the University of Economics Ho Chi Minh City; the third is affiliated with TD Medical Equipment Co., Ltd.

## Scope and versions

- The fixed OCR cohort contains 275 selected original JPEG photographs (`IMG_1.jpg`–`IMG_275.jpg`). The planned public Zenodo release instead contains text-blurred PNG derivatives with the same ID stems. An optical rerun on the blurred PNGs may differ from the reported inference on original JPEGs. `data/image_id_crosswalk.csv` maps these to the archived IDs used by the frozen OCR predictions. Nine other physical files sharing archived IDs were excluded under the stated selection rule.
- The current reference is the revised `Label.txt` in the companion image set, SHA-256 `7649c3e4aacb26184a1309268155cd4c9afc57754fa47474387b5aee132f8ae3`. `data/ground_truth/ground_truth_tokens.json` and `labels_275.txt` contain its 1,098 instances in 275 images (895 unique strings within images; 7,261 instance characters). `data/ground_truth/public_ids/` contains equivalent annotations keyed by public image ID.
- `data/frozen_predictions/` has four complete frozen OCR outputs. Running this package recomputes metrics and historical invoice-decision consistency. It does not rerun optical inference.
- The archived decision trace used the original extractor, giving Tier 1 for 46/275 Server and 44/275 Mobile images, or 46/56 and 44/56 in the reference-covered cohort. A later invoice-only whitespace rule was evaluated separately; it is not silently substituted into this historical replay.
- The archived decision CSV still contains strata from the former reference. The main runner recomputes strata from the revised annotations and requires a full calendar date: 56 reference-covered, 132 incomplete, and 87 with no full-triad invoice reference. A previous 131/88 calculation accepted one year--month value as a full date; that classification is superseded. The OCR and invoice Tier decisions themselves do not change.
- The 50-image annotator audit is in `data/annotation_audit/`. The second-annotator transcriptions agree with the final revised Author 1 labels on 205/205 supplied boxes (100.00% token-level and 1,368/1,368 character-level agreement after two Author 1 corrections). Polygons were supplied rather than independently drawn by the second annotator. This evidence is limited to the 50-image sample.

## Run the checks

Install Python 3.9 or newer with the packages in `requirements.txt`, then run from this directory:

```bash
python run_all_evaluations.py
python scripts/verify_public_ids.py
python scripts/count_preserving_sensitivity.py
python scripts/verify_annotator2_50.py
python scripts/invoice_policy/replay.py
```

The main runner asserts these current-reference Server results: exact TP 736, FP 30, FN 362; instance exact F1 0.7897; unique-string exact F1 0.8862; instance CER 0.2891; unique CER 0.1552. Mobile exact TP/FP/FN is 645/17/453. The global correction ablation reduces Server exact TP to 690 and F1 to 0.7403. There are 25 GT-linked proxy clusters in the paired F1 bootstrap. The separate source-item-preserving sensitivity yields Server 903 TP, 32 FP, 195 FN, F1 0.8883; those OCR items have not been verified as separate physical label instances.

`evaluation_run.log` records a successful replay. The historical raw-OCR mutation trace in `data/mutation_audit/reproduced_table3e_mutations.csv` was classified against an earlier 1,078-instance reference. `retained_candidate_mutations_1098gt.csv` gives the current 48 retained-candidate changes: 46 matched-to-unmatched and two unmatched-to-unmatched.

The invoice-policy replay reproduces all 550 archived decisions before testing the later, exploratory rule that removes internal spaces from REF values **only for invoice comparison**. The rule leaves OCR predictions and OCR scoring unchanged. It yields Tier 1 for 46/275 Server and 53/275 Mobile images; its 15 changed decisions are listed in `results/invoice_space_replay/all550.csv`. This post hoc result does not establish performance on an independent sample.

## Data, licenses and limits

The planned Zenodo archive contains 275 text-blurred PNG derivatives and a 50-image inspection subset. This GitHub package holds code, reference annotations, frozen predictions and the public-ID crosswalk. Source code is MIT licensed; derived annotations and images are prepared under CC BY-NC 4.0. GitHub code and computational records are public at https://github.com/tranhoang31251027696/ivd-reagent-ocr-invoice-matching. The separate Zenodo image DOI is pending and should be inserted only after publication of that record. Unredacted commercial invoices are not distributed. The parsed invoice reference pool, OCR predictions, code, version record and model-weight hashes are included for computational replay. The OCR environment record is not a complete transitive lock, and independent-machine optical inference has not been demonstrated.

The main OCR task is open-set token extraction, so it reports TP, FP and FN; TN is not defined without a specified negative token universe. Tier 1 denotes retrospective invoice-content agreement, not verified physical product association or shipment release.

## Additional invoice-reference sensitivity

The primary analysis retains the original 29-row fixed invoice pool and its 56 reference-covered images. Nine later-available distinct PDF invoice contents contributed 31 additional parsed row occurrences; the expanded pool has 60 rows and 37 distinct REF/LOT/EXP triads. On the same 275 images and frozen OCR outputs, reference coverage rises to 65 images. Tier 1 content agreement rises from 46 to 55 images for PaddleOCR Server and from 44 to 53 for Mobile. These are retrospective reference-availability sensitivities, not independent shipment-event validation.

The 31 derived rows, without prices or buyer details, are in `data/invoice_expansion/new_invoice_rows_anonymized.json`. Run `python scripts/invoice_expansion/replay.py` to reproduce both pools and the 550 case-level decisions in `results/invoice_expansion/`. The raw commercial PDFs are not included.

## Text-blurred Zenodo image derivatives

`scripts/image_text_blur/` contains the image-derivation code, cached detector polygons and manual text-region correction record. `render_cached_text_blur.py` can reproduce the released PNGs exactly when supplied with the original JPEGs and reference polygons; `generate_text_blurred_images.py` reruns the detectors. See `scripts/image_text_blur/README_IMAGE_TEXT_BLUR.md`. The original JPEGs are not in this GitHub package or the planned public Zenodo image archive.

## Reviewer 1 diagnostic provenance

`results/r1_diagnostics/` contains archived barcode and 12-image preprocessing pilot case records, plus the strict field-aware correction audit. The latter originally used a superseded 1,078-instance reference. Run `python scripts/r1_diagnostics/reconcile_field_aware.py` to verify that the archived rule changed zero OCR candidates and that unchanged frozen outputs score against the current 1,098-instance reference at the Table 3 exact F1 values: 0.7897 Server, 0.7330 Mobile, 0.6766 EasyOCR and 0.4378 Tesseract. See the diagnostic README for scope and input-image limitations.
