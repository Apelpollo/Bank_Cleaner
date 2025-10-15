import json
from pathlib import Path

LINEAGE_PATH = Path("data/lineage_logs/lineage_log.json")

def track_lineage(original_data, cleaned_data):
    changes = {}
    for col in original_data.columns:
        # Convertir numpy.int64 a int nativo de Python
        changes[col] = int((original_data[col] != cleaned_data[col]).sum())
    LINEAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LINEAGE_PATH, "w") as f:
        json.dump(changes, f, indent=4)
    return changes
