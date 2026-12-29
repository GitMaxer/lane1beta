"""Synthetic, safe ordinary checkpoint parser-boundary regressions."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from ziwago.organism import flat as fm
from ziwago.evaluation.gates import CheckpointCompatibilityError

def make(path,value=7):
    torch.save({'x':torch.tensor([value])},path)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def test_verified_ordinary_snapshot(tmp_path, monkeypatch):
    p=tmp_path/'ordinary.pt'; expected=make(p); actual=torch.load; handles=[]
    def observing_load(handle, **kw):
        assert hasattr(handle,'read') and handle.seekable() and handle.tell()==0
        assert kw=={'map_location':'cpu','weights_only':True}; handles.append(handle)
        make(p,9)
        return actual(handle,**kw)
    monkeypatch.setattr(fm.torch,'load',observing_load)
    payload,mmap=fm._load_trusted_ordinary_checkpoint_payload(p,expected)
    assert payload['x'].item()==7 and mmap is False and len(handles)==1 and handles[0].closed

@pytest.mark.parametrize('which',['digest','bound','nonregular','symlink','malformed_digest'])
def test_admission_precedes_parse(tmp_path,monkeypatch,which):
    p=tmp_path/'ordinary.pt'; expected=make(p); options={}
    if which=='digest': expected='0'*64
    elif which=='bound': options['max_bytes']=1
    elif which=='nonregular': p=tmp_path
    elif which=='malformed_digest': expected='invalid'
    else:
        link=tmp_path/'link.pt'
        try:link.symlink_to(p)
        except OSError:pytest.skip('symlink not available')
        p=link
    def forbidden(*args,**kwargs): pytest.fail('parser invoked on rejected input')
    monkeypatch.setattr(fm.torch,'load',forbidden)
    with pytest.raises(CheckpointCompatibilityError): fm._load_trusted_ordinary_checkpoint_payload(p,expected,**options)

def test_parser_failure_closes_snapshot(tmp_path,monkeypatch):
    p=tmp_path/'ordinary.pt'; p.write_bytes(b'not a checkpoint')
    expected=hashlib.sha256(p.read_bytes()).hexdigest(); handles=[]
    def fail(handle,**kw): handles.append(handle); raise RuntimeError('parse failed')
    monkeypatch.setattr(fm.torch,'load',fail)
    with pytest.raises(RuntimeError,match='parse failed'): fm._load_trusted_ordinary_checkpoint_payload(p,expected)
    assert len(handles)==1 and handles[0].closed

def test_public_seam_canonical_validation_reads_verified_snapshot(tmp_path,monkeypatch):
    p=tmp_path/'ordinary.pt'; expected=make(p); actual=torch.load; calls=[]
    def observing_load(handle,**kw):
        assert not isinstance(handle,(str,Path))
        make(p,9)
        return actual(handle,**kw)
    monkeypatch.setattr(fm.torch,'load',observing_load)
    monkeypatch.setattr(fm,'require_quiescent_prediction_credit',lambda *args:None)
    class StopBeforeAcceptance(Exception):pass
    def validate(payload,**kw):
        calls.append(payload['x'].item()); assert kw['expected_tokenizer_sha256']=='synthetic'
        raise StopBeforeAcceptance
    monkeypatch.setattr(fm,'validate_self_contained_checkpoint',validate)
    owner=SimpleNamespace(spiking_language_loop=None,tokenizer_sha256='synthetic')
    with pytest.raises(StopBeforeAcceptance):
        fm.ZiwagoPureSynapticDialogueOrganismV14.load_self_contained_checkpoint(owner,p,trusted_sha256=expected)
    assert calls==[7] and vars(owner)==dict(spiking_language_loop=None,tokenizer_sha256='synthetic')
