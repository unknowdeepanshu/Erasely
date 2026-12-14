"""Download the big-lama ONNX export (Apache-2.0) and verify its checksum.

    python scripts/download_lama.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402

URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"


def main() -> None:
    path = Path(settings.lama_model_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL} (about 208 MB)...")
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"Checksum mismatch for {path}: {digest}")
    print(f"[ok] {path.resolve()}")


if __name__ == "__main__":
    main()
