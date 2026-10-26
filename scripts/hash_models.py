"""Write models/SHA256SUMS.json for every non-empty model file."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.security.model_integrity import MANIFEST, sha256_file  # noqa: E402

out = {
    p.relative_to(ROOT).as_posix(): sha256_file(p)
    for p in sorted((ROOT / "models").iterdir())
    if p.is_file() and p.suffix in {".pt", ".zip", ".joblib", ".pkl"} and p.stat().st_size > 0
}
MANIFEST.write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {len(out)} hashes to {MANIFEST.relative_to(ROOT)}")
