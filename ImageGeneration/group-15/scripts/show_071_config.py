from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
print(json.dumps(json.loads((root/'configs/071.json').read_text(encoding='utf-8')),ensure_ascii=False,indent=2))
