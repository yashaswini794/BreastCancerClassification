Heuristic Mammogram Analyzer

This is a best-effort, non-diagnostic script that scans a folder of mammogram images and produces text reports per image.

Usage:

1. (Optional) create Python venv and install requirements:

   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt

2. Run the analyzer (example):

   python mammo_heuristic_analysis.py --root "d:/fyp/01_Radiological_Images" --limit 200

Outputs are written to `analysis_reports/` in the current working directory. A summary CSV file is also generated at `analysis_reports/summary.csv`.

Limitations:
- Heuristic-only — not a substitute for radiologist interpretation.
- Works best when Pillow and numpy are installed.
- Slower on very large image sets; use `--limit` to control processing.

Deep learning support:
- New deep learning script: `scripts/mammo_dl_analysis.py`
- Requires PyTorch and torchvision in addition to Pillow and numpy.
- Supports `train` and `infer` modes for CNN-based classification.

Training example:

```powershell
python scripts/mammo_dl_analysis.py --mode train --data-root "data/train" --output-dir "models" --epochs 10 --batch-size 16
```=-
Inference example:

```powershell
python scripts/mammo_dl_analysis.py --mode infer --infer-root "d:/fyp/01_Radiological_Images" --model-path "models/mammo_model.pth" --output-dir "analysis_reports"
```

If you want, I can also help adapt this script to your current image folder layout and label setup.