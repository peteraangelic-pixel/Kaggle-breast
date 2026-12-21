"""Rebuild the Kaggle notebook without output, data or notebook dependencies."""
import json
from pathlib import Path

here = Path(__file__).parent
src = (here / "model.py").read_text()
parts = [0, src.index("def transform("), src.index("class Cox:"), src.index("def rank_blend("),
         src.index('if __name__'), len(src)]
titles = [
    "# Day 99 | Novartis breast cancer progression\n\nAttach the competition data, use CPU, disable Internet, then Save Version (Run All). "
    "This offline notebook uses the patient table and eight related tables. No data downloads or package installs. "
    "No patient-level output is displayed. Research competition only.\n\n"
    "## 1. Patient features\nOnly observations through Day 99. The registry does not identify trial-only associations.",
    "## 2. Validation and censoring\nClip and scale within the training fold. Higher risk means earlier progression. "
    "Tied event times only contribute when one patient is censored.",
    "## 3. Survival models\nFit penalized proportional hazards and shallow trees with Breslow ties.",
    "## 4. Study-specific ranks\nThe fixed blend uses 45% core, 30% extended and 25% tree ranks. "
    "Validation averages ten held-out fold scores. The missing-questionnaire stress test is a sensitivity check. "
    "Neither score measures trial performance.",
    "## 5. Run and export\nThe interactive test set contains placeholders. Scoring replaces it with hidden patients. "
    "Only submission.csv is written."
]
cells = []
for i, title in enumerate(titles):
    cells.append(dict(cell_type="markdown", metadata={}, source=title.splitlines(True)))
    cells.append(dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                      source=src[parts[i]:parts[i+1]].splitlines(True)))
nb = dict(nbformat=4, nbformat_minor=4, cells=cells,
          metadata={"kernelspec":dict(name="python3", display_name="Python 3", language="python"),
                    "language_info":{"name":"python"}})
(here / "day99.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
