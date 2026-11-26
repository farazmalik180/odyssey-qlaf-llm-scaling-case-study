from pathlib import Path
import hashlib, json, time
root = Path(__file__).resolve().parents[1]
items = {}
for p in sorted(root.rglob('*')):
    if p.is_file() and '.pytest_cache' not in p.parts and '__pycache__' not in p.parts:
        items[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
out = root/'expected'/'sha256_manifest.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({'created_utc': time.time(), 'files': items}, indent=2))
print(out)
