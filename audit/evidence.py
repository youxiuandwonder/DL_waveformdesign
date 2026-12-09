"""Archive raw experiment arrays with a case manifest and integrity digest."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def write_case(path, metadata, **arrays):
    """Write the actual outputs of an experiment, without reconstructing any field."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("case path must use the .npz extension")
    if "metadata_json" in arrays:
        raise ValueError("pass metadata as the separate dictionary")
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("case fields must not require pickle")
    metadata = {
        **metadata,
        "schema_version": 1,
        "arrays": {
            key: {"shape": list(value.shape), "dtype": value.dtype.name}
            for key, value in arrays.items()
        },
    }
    metadata_json = json.dumps(metadata, ensure_ascii=False, allow_nan=False, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, metadata_json=np.asarray(metadata_json), **arrays)
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    manifest = path.with_suffix(".json")
    manifest.write_text(json.dumps({
        **metadata,
        "file": path.name,
        "sha256": digest,
    }, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    return digest

