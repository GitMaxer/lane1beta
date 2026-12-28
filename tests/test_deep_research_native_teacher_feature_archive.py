import hashlib
import numpy as np
import torch
import pytest
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_teacher_feature_archive import canonical_receipt_sha256,load_teacher_features

def archive(tmp_path):
    p=tmp_path/"features.npz";x=torch.tensor([[1.,2.],[3.,4.]]);y=(1,2);np.savez_compressed(p,x=x.numpy(),labels=np.array(y,dtype=np.int64))
    receipts=[dict(split="train",key="a",positions=[dict(eventful=True,target=t,feature_sha256=data_sha256(v)) for t,v in zip(y,x)])]
    m=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),source_anchor_W_sha256="a"*64,
           feature_matrix_sha256=data_sha256(x),labels_sha256=data_sha256(y),training_only=True,canonical_receipt_json_sha256=canonical_receipt_sha256(receipts))
    return p,m,receipts,x,y

def test_exact_teacher_archive_reuse_and_foreign_anchor_refused(tmp_path):
    p,m,r,x,y=archive(tmp_path)
    a,b=load_teacher_features(p,m,r,expected_anchor_sha256="a"*64,expected_archive_sha256=m["sha256"])
    assert torch.equal(a,x) and b==y
    with pytest.raises(ValueError):load_teacher_features(p,m,r,expected_anchor_sha256="b"*64,expected_archive_sha256=m["sha256"])

def test_changed_target_and_tampered_bytes_refused_even_when_receipt_rehashed(tmp_path):
    p,m,r,x,y=archive(tmp_path)
    r[0]["positions"][0]["target"]=9
    m["canonical_receipt_json_sha256"]=canonical_receipt_sha256(r)
    with pytest.raises(ValueError,match="per-row"):load_teacher_features(p,m,r,expected_anchor_sha256="a"*64,expected_archive_sha256=m["sha256"])
    p.write_bytes(p.read_bytes()[:-1]+b"x")
    with pytest.raises(ValueError,match="digest"):load_teacher_features(p,m,r,expected_anchor_sha256="a"*64,expected_archive_sha256=m["sha256"])
