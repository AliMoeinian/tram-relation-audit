"""Check the SHA-256 manifest for the public TRAM Relation audit files."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "PUBLIC_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        path = root / name
        if not path.is_file():
            raise SystemExit(f"Missing bundle file: {name}")
        with path.open("rb") as handle:
            observed = hashlib.file_digest(handle, "sha256").hexdigest()
        if observed != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
    print(f"PASS: {len(manifest)} public files")


if __name__ == "__main__":
    main()
