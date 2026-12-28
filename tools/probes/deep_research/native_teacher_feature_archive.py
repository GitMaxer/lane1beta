"""Small data-only native teacher feature receipts: exact reuse, no authority.

Independently pinned manifest/source W required. A physical observation is
not recreated by parsing its vectors; this loader only verifies stored bytes
and source coordinates for detached research on the same anchor.
"""
from __future__ import annotations
import hashlib,io,json,re,zipfile
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

MAX_ARCHIVE_BYTES=32*1024*1024
MAX_ROWS=4096
MAX_DIM=4096
_SHA=re.compile(r"^[0-9a-f]{64}$")


def canonical_receipt_sha256(receipts):
    return hashlib.sha256(json.dumps(receipts,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def load_teacher_features(path,manifest,receipts,*,expected_anchor_sha256,expected_archive_sha256):
    if (type(manifest) is not dict or type(receipts) is not list or not receipts
            or type(expected_anchor_sha256) is not str or not _SHA.fullmatch(expected_anchor_sha256)
            or type(expected_archive_sha256) is not str or not _SHA.fullmatch(expected_archive_sha256)
            or manifest.get("source_anchor_W_sha256")!=expected_anchor_sha256
            or manifest.get("sha256")!=expected_archive_sha256
            or manifest.get("canonical_receipt_json_sha256")!=canonical_receipt_sha256(receipts)
            or manifest.get("training_only") is not True):
        raise ValueError("teacher archive pin or receipt mismatch")
    p=Path(path);size=p.stat().st_size
    if type(manifest.get("bytes")) is not int or size!=manifest["bytes"] or not 1<=size<=MAX_ARCHIVE_BYTES:
        raise ValueError("teacher archive byte budget")
    raw=p.read_bytes()
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=expected_archive_sha256:
        raise ValueError("teacher archive byte digest mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        items=z.infolist()
        if (len(items)!=2 or {i.filename for i in items}!={"x.npy","labels.npy"}
                or sum(i.file_size for i in items)>MAX_ARCHIVE_BYTES):
            raise ValueError("teacher archive member budget")
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        xx=data["x"];yy=data["labels"]
    if (xx.dtype!=np.float32 or xx.ndim!=2 or not 1<=xx.shape[0]<=MAX_ROWS or not 1<=xx.shape[1]<=MAX_DIM
            or yy.dtype!=np.int64 or yy.shape!=(len(xx),) or not np.isfinite(xx).all()
            or np.any(yy<0)):
        raise ValueError("teacher archive canonical feature geometry")
    x=torch.from_numpy(xx.copy());labels=tuple(int(t) for t in yy)
    if data_sha256(x)!=manifest.get("feature_matrix_sha256") or data_sha256(labels)!=manifest.get("labels_sha256"):
        raise ValueError("teacher archive feature/target digest mismatch")
    events=[];keys=set()
    for rec in receipts:
        if (type(rec) is not dict or rec.get("split")!="train" or type(rec.get("key")) is not str
                or rec["key"] in keys or type(rec.get("positions")) is not list):
            raise ValueError("teacher archive invalid train receipt")
        keys.add(rec["key"])
        for row in rec["positions"]:
            if type(row) is not dict or type(row.get("eventful")) is not bool:
                raise ValueError("teacher archive invalid event")
            if row["eventful"]:events.append(row)
    if (len(events)!=len(labels) or any(row.get("target")!=t or row.get("feature_sha256")!=data_sha256(v)
                                       for row,t,v in zip(events,labels,x,strict=True))):
        raise ValueError("teacher archive physical per-row receipt mismatch")
    return x,labels
