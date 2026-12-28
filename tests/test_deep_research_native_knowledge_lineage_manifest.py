from dataclasses import asdict,replace
import hashlib,json,os,subprocess,sys
import pytest

from tools.probes.deep_research.native_knowledge_lineage import KnowledgeLineage
from tools.probes.deep_research.native_knowledge_lineage_manifest import (
    ManifestPin,encode_manifest,decode_index,publish_lineage,restore_lineage,
    _archive_path,_manifest_path,
)
from test_deep_research_native_knowledge_journal import Fixture,KEY
from test_deep_research_native_knowledge_lineage import freeze,append


def fixture():
    f=Fixture();a,=f.commit(f.write("A",17));c1=append(KnowledgeLineage.empty(),freeze(f))
    g=Fixture();g.commit(g.write("A",18,begin=4,end=8));c2=append(c1,freeze(g))
    return c1,c2


def test_content_addressed_generations_no_duplicate_archive_or_mutable_pointer(tmp_path):
    a,b=fixture()
    p=publish_lineage(tmp_path,a,expected_head=a.head)
    q=publish_lineage(tmp_path,b,expected_head=b.head)
    assert p!=q and len(list(tmp_path.glob("archive-*")))==2 and len(list(tmp_path.glob("lineage-*")))==2
    assert publish_lineage(tmp_path,b,expected_head=b.head)==q
    assert len(list(tmp_path.iterdir()))==4
    old=restore_lineage(tmp_path,expected_pin=p);new=restore_lineage(tmp_path,expected_pin=q)
    assert old==a and new==b
    assert not hasattr(new,"qualify")
    for t in range(10):
        for tx in range(3):
            assert b.project(KEY,valid_at=t,known_at=tx,expected_head=b.head)==new.project(KEY,valid_at=t,known_at=tx,expected_head=q.lineage_head)
    with pytest.raises(ValueError):publish_lineage(tmp_path,b,expected_head=a.head)


def test_wrong_pin_missing_archive_corruption_and_no_discovery_fallback(tmp_path):
    a,b=fixture();p=publish_lineage(tmp_path,a,expected_head=a.head);q=publish_lineage(tmp_path,b,expected_head=b.head)
    with pytest.raises(ValueError):restore_lineage(tmp_path,expected_pin=replace(q,lineage_head=p.lineage_head))
    path=_archive_path(tmp_path,b.histories[-1].pin);raw=path.read_bytes();path.unlink()
    with pytest.raises(FileNotFoundError):restore_lineage(tmp_path,expected_pin=q)
    assert restore_lineage(tmp_path,expected_pin=p)==a
    path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    with pytest.raises(ValueError):restore_lineage(tmp_path,expected_pin=q)
    with pytest.raises(ValueError):publish_lineage(tmp_path,b,expected_head=b.head)
    assert path.read_bytes()!=raw


def test_manifest_canonical_schema_damaged_link_offset_and_rollback(tmp_path):
    a,b=fixture();raw,q=encode_manifest(b,expected_head=b.head)
    def repin(x):return ManifestPin(hashlib.sha256(x).hexdigest(),q.lineage_head,len(x))
    obj=json.loads(raw);obj["index"]["links"][1]["transaction_offset"]=0
    tampered=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
    for x in (tampered,raw+b" ",raw.replace(b'"schema":',b'"schema":"wrong","schema":',1),
              raw.replace(b'"ordinal":1',b'"ordinal":true',1)):
        with pytest.raises(ValueError):decode_index(x,expected_pin=repin(x))
    old,p=encode_manifest(a,expected_head=a.head)
    with pytest.raises(ValueError):decode_index(old,expected_pin=ManifestPin(p.sha256,q.lineage_head,p.byte_count))


def test_interrupted_publication_preserves_previous_and_no_valid_new_manifest(tmp_path,monkeypatch):
    from tools.probes.deep_research import native_knowledge_lineage_manifest as m
    a,b=fixture();p=publish_lineage(tmp_path,a,expected_head=a.head)
    raw,q=encode_manifest(b,expected_head=b.head);real=m._publish_bytes
    def fail(path,data):
        if path.name.startswith("lineage-"):raise OSError("injected final manifest interruption")
        return real(path,data)
    with monkeypatch.context() as x:
        x.setattr(m,"_publish_bytes",fail)
        with pytest.raises(OSError):publish_lineage(tmp_path,b,expected_head=b.head)
    assert restore_lineage(tmp_path,expected_pin=p)==a
    assert not _manifest_path(tmp_path,q).exists()
    assert _archive_path(tmp_path,b.histories[-1].pin).exists()
    with pytest.raises(FileNotFoundError):restore_lineage(tmp_path,expected_pin=q)
    assert publish_lineage(tmp_path,b,expected_head=b.head)==q
    assert restore_lineage(tmp_path,expected_pin=q)==b


def test_symlink_refusal_and_no_overwrite_on_manifest_path(tmp_path):
    a,b=fixture();raw,q=encode_manifest(b,expected_head=b.head)
    target=tmp_path/"different";target.write_bytes(raw)
    final=_manifest_path(tmp_path,q);final.symlink_to(target)
    with pytest.raises(OSError):publish_lineage(tmp_path,b,expected_head=b.head)
    with pytest.raises(OSError):restore_lineage(tmp_path,expected_pin=q)
    assert target.read_bytes()==raw


def test_fresh_independent_process_read_and_no_original_owner(tmp_path):
    a,b=fixture();q=publish_lineage(tmp_path,b,expected_head=b.head)
    code='''import json,sys
from dataclasses import asdict
from tools.probes.deep_research.native_knowledge_lineage_manifest import ManifestPin,restore_lineage
p=ManifestPin(**json.loads(sys.argv[2]));c=restore_lineage(sys.argv[1],expected_pin=p)
print(json.dumps(asdict(c.project(("instrument","calibration","lab"),valid_at=5,known_at=2,expected_head=c.head))))
'''
    got=subprocess.check_output([sys.executable,"-c",code,str(tmp_path),json.dumps(asdict(q))],text=True)
    assert json.loads(got)==json.loads(json.dumps(asdict(b.project(KEY,valid_at=5,known_at=2,expected_head=b.head))))


def test_byte_budget_preflight_and_forged_total_counts(tmp_path):
    from tools.probes.deep_research.native_knowledge_lineage_manifest import MAX_MANIFEST_BYTES
    a,b=fixture();raw,q=encode_manifest(b,expected_head=b.head)
    with pytest.raises(ValueError):ManifestPin("a"*64,"b"*64,MAX_MANIFEST_BYTES+1)
    # A tampered manifest with matching new byte pin and unchanged logical head
    # still cannot lie about exact retained row or transaction totals.
    good=publish_lineage(tmp_path,b,expected_head=b.head)
    obj=json.loads(raw);obj["index"]["row_count"]+=1
    x=json.dumps(obj,sort_keys=True,separators=(",",":")).encode();p=ManifestPin(hashlib.sha256(x).hexdigest(),q.lineage_head,len(x))
    _manifest_path(tmp_path,p).write_bytes(x)
    with pytest.raises(ValueError,match="index mismatch"):restore_lineage(tmp_path,expected_pin=p)
    assert restore_lineage(tmp_path,expected_pin=good)==b
