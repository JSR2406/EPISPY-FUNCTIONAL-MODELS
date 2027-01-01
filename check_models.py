"""Offline byte identity checks only. Never deserialize unknown artifacts."""
import hashlib
import json
import os
import stat
from pathlib import Path

INVENTORY = Path(__file__).with_name("artifact_inventory.json")
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024

def inventory():
    return json.loads(INVENTORY.read_text(encoding="utf-8"))

def verify_blob(path: Path, expected_size: int, expected_git_sha: str):
    # Hash Git blob bytes only; data files and unknown paths are never opened.
    if not 0 <= expected_size <= MAX_ARTIFACT_BYTES:
        return "invalid_metadata"
    if path.is_symlink():
        return "unsafe_path"
    if not path.is_file():
        return "missing"
    try:
        flags = os.O_RDONLY | getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_NONBLOCK",0)
        descriptor = os.open(path,flags)
    except OSError:
        return "unreadable"
    h = hashlib.sha1()
    h.update(f"blob {expected_size}\0".encode())
    count=0
    with os.fdopen(descriptor,"rb") as handle:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            return "unsafe_path"
        if metadata.st_size != expected_size:
            return "size_mismatch"
        while chunk := handle.read(65536):
            count += len(chunk)
            if count > expected_size:
                return "size_mismatch"
            h.update(chunk)
    return "byte_identity_match" if count == expected_size and h.hexdigest() == expected_git_sha else "blob_mismatch"


def audit_local(root: Path):
    """Verify only known model byte identity, not provenance/safety/accuracy."""
    expected = inventory()
    known = {"feature_scaler.pkl","model_cancer.pkl","model_diabetes.pkl","model_heart.pkl","model_hypertension.pkl","model_rare_disease.pkl"}
    paths = [item.get("path") for item in expected["artifacts"]]
    if len(paths) != len(known) or set(paths) != known:
        raise ValueError("unexpected inventory paths")
    return {"source_commit":expected["source_commit"],"deserialization":False,
            "clinical_validation":False,"identity_only":True,
            "artifacts":[{"path":item["path"],"status":verify_blob(root/item["path"],item["bytes"],item["git_blob_sha1"])}
                         for item in expected["artifacts"]]}

if __name__ == "__main__":
    # Default only lists already recorded metadata; no local binary read.
    import sys
    print(json.dumps(audit_local(Path(__file__).parent) if sys.argv[1:]==["--verify-bytes"] else inventory(),indent=2))
