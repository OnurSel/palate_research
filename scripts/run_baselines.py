"""B5 baselines on the validation split: most-popular and Palate's heuristic."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stepstone.evaluate import load_split, evaluate  # noqa: E402
from stepstone.baselines import MostPopular, PalateHeuristic  # noqa: E402

split = load_split("val")
for name, model in [("B5_MostPop", MostPopular()), ("B5_PalateHeuristic", PalateHeuristic())]:
    res = evaluate(model.fit(split), split, name)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
