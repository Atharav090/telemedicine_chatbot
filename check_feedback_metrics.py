import json
from pathlib import Path
p = Path('feedback.jsonl')
if not p.exists():
    print('feedback.jsonl missing')
    raise SystemExit(0)

tot = 0
helpful = 0
for line in p.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    d = json.loads(line)
    tot += 1
    if d.get('type') in ['helpful', 'like', 'positive', 'good']:
        helpful += 1

print('tot', tot, 'helpful', helpful, 'rate', helpful / tot if tot else 0)
