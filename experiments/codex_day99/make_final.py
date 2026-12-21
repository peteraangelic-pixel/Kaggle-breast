"""Generate an inference notebook without any validation records, scores or attachments."""
import json
from pathlib import Path

here = Path(__file__).parent
base, candidate, final = [(here/f).read_text() for f in ("model.py","candidate.py","finalists.py")]
parts = [
    ("# Novartis Day 99 | Survival ranking\n\nPrivate offline CPU run. Use the official competition input. Training and scoring are separated by patient. "
     "This notebook retrains on the full registry each time. There are no fitted artifacts or competition records in the source.\n\n"
     "## 1. Read the nine tables per split\nUse observations available by day 99. Do not model patient identifiers or study type.",
     base[:base.index("def concordance")]),
    ("## 2. Censored survival outcomes\nThe Cox model uses Breslow ties. Splits and clipping thresholds in the trees are learned on registry records only.",
     base[base.index("class Cox:"):base.index("def rank_blend")]),
    ("## 3. Feature panels and additional estimators\nThe pairwise model compares an earlier progression to a patient still at risk, including same-day censoring. "
     "Extra Trees estimate a null-model martingale residual.",
     candidate),
    ("## 4. Study-specific ranking\nThe four-model ensemble combines two regularized Cox models, Cox gradient trees and Extra Trees. "
     "The pairwise model provides a separate ranking. The two rankings are combined with equal weights inside each study. "
     "These are relative scores for the competition only.",
     final.replace("from model import Cox, transform, load_features, ID\n","").replace("from candidate import panels, extra_risk, rankfit\n","")),
    ("## 5. Generate submission.csv\nRead all test identifiers dynamically. Verify the template and finite predictions before writing.",
     base[base.index("def locate"):base.index("@threadpool_limits")]+"with threadpool_limits(limits=1):\n    submit_final(locate())\n")
]
cells = []
for title, src in parts:
    compile(src, "cell", "exec")
    cells.append(dict(cell_type="markdown", metadata={}, source=title.splitlines(True)))
    cells.append(dict(cell_type="code", metadata={}, outputs=[], execution_count=None, source=src.splitlines(True)))
nb = json.loads((here / "day99.ipynb").read_text())
nb["cells"] = cells
(here / "day99_rank.ipynb").write_text(json.dumps(nb,indent=1)+"\n")
