"""Exact compressed experimental corpus, not authority to execute."""
import gzip
import hashlib
import json
from pathlib import Path
HERE = Path(__file__).parent

def test_gy26_archive_integrity():
    rows = json.loads((HERE / "GY26_BENCHMARK_ARCHIVES.json").read_text())
    assert len(rows) == 12
    assert len({r["original"] for r in rows}) == len(rows)
    for row in rows:
        encoded = (HERE / row["archive"]).read_bytes()
        decoded = gzip.decompress(encoded)
        assert len(encoded) == row["archive_size"]
        assert len(decoded) == row["original_size"]
        assert hashlib.sha256(encoded).hexdigest() == row["archive_sha256"]
        assert hashlib.sha256(decoded).hexdigest() == row["original_sha256"]
        if row["original"].endswith(".json"):
            assert json.loads(decoded)
        else:
            compile(decoded, row["original"], "exec")
