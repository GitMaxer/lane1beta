"""Cross-process portable historical archive; fresh native evidence is separate."""
from dataclasses import asdict,replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.probes.deep_research.native_knowledge_archive import (
    ArchivePin, MAX_BYTES, compare_fresh_observations, decode_archive, encode_archive,
    load_archive, publish_archive, validate_reobservation,
)
from tools.probes.deep_research.native_knowledge_journal import Claim
from test_deep_research_native_knowledge_journal import Fixture, KEY, OTHER


def frozen_history():
    f=Fixture()
    a,=f.commit(f.write("A",17))
    b,=f.commit(f.write("B",18))
    c,=f.commit(f.write("A",18,begin=4,end=10,previous=a.version_sha256))
    d,=f.commit(f.write("B",91,begin=6,operation="retract",previous=b.version_sha256))
    e,=f.commit(f.write("A",92,begin=10,operation="retract",previous=c.version_sha256))
    pin=f.j.head
    audit=f.j.audit(expected_head=pin)
    return f,audit


def fresh_for(f,old,*,step=None,tick=None,value=17,source_sha=None,begin=None,end="same",previous=None,operation=None):
    """External controlled same-content re-observation, actual native tick/store."""
    h=f.h; d=f.d; c=old.claim; f.ticks+=1
    step=old.binding.observed_step+1 if step is None else step
    tick=old.binding.observed_tick+1 if tick is None else tick
    source_sha=c.source_sha256 if source_sha is None else source_sha
    u=h.step(torch.rand(1,32,generator=f.generator),ach=.7,adenosine=.1,learn=False)
    before=set(d.episodes_vsa);eid=d.next_ep_id;rev=f.w.revision
    assert h.store_episode(u.ec,u.dg,u.ca3,.5,.2,context=h._context_ema,
        language_payload={"query":u.ca3.flatten(),"target_ids":[value],"key":f"fresh-{eid}"},
        chronology={"source_sha256":source_sha,"trajectory_id":c.source,"step":step,"tick":tick,
                    "previous_tick":None if step==0 else old.binding.observed_tick})
    after=set(d.episodes_vsa)
    f.w.refresh(d,expected_revision=rev,added=tuple(sorted(after-before)),removed=tuple(sorted(before-after)))
    return Claim(c.key,c.source,c.valid_from if begin is None else begin,c.valid_to if end=="same" else end,
                 operation or c.operation,previous,eid,source_sha)


def test_canonical_roundtrip_all_history_after_native_close(tmp_path):
    f,audit=frozen_history()
    raw,pin=encode_archive(audit,expected_head=audit.head)
    assert raw==encode_archive(audit,expected_head=audit.head)[0]
    assert b"target_ids" not in raw and b"query_context" not in raw
    path=tmp_path/"history.json"
    assert publish_archive(path,audit,expected_head=audit.head)==pin
    assert path.read_bytes()==raw
    f.w.close(f.d,expected_revision=f.w.revision)
    restored=load_archive(path,expected_pin=pin)
    assert restored.audit==audit and not hasattr(restored,"qualify")
    for t in range(14):
        for tx in range(6):
            assert restored.project(KEY,valid_at=t,known_at=tx,expected_pin=pin)==f.project(t,tx)
    with pytest.raises(ValueError):restored.project(KEY,valid_at=0,known_at=6,expected_pin=pin)
    with pytest.raises(ValueError):restored.project(KEY,valid_at=0,known_at=1,expected_pin=replace(pin,sha256="b"*64))


def test_external_pin_corruption_truncation_rollback_and_canonical_schema():
    f,audit=frozen_history();raw,pin=encode_archive(audit,expected_head=audit.head)
    for x in (raw[:-1],raw+b" ",raw.replace(b'"agreement"',b'"dishonest"'),b"{}"):
        if x!=raw:
            with pytest.raises(ValueError):decode_archive(x,expected_pin=pin)
    def repin(x, head=audit.head):
        return ArchivePin(hashlib.sha256(x).hexdigest(),head,len(x))
    # Even a supplied byte pin cannot bypass the independently fixed head/schema.
    root=json.loads(raw)
    root["audit"]["rows"][0]["value_sha256"]="b"*64
    changed=json.dumps(root,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    with pytest.raises(ValueError):decode_archive(changed,expected_pin=repin(changed))
    for x in (raw+b" ", raw.replace(b'"schema":',b'"schema":"evil","schema":',1),
              raw.replace(b'"transaction":1',b'"transaction":1.0',1),
              raw.replace(b'"transaction":1',b'"transaction":true',1),
              raw.replace(b'"valid_from":0',b'"valid_from":-0',1),
              raw.replace(b'"schema":',b'"extra":1,"schema":',1),
              b"["*2000+b"]"*2000):
        with pytest.raises(ValueError):decode_archive(x,expected_pin=repin(x))
    with pytest.raises(ValueError):ArchivePin("a"*64,"b"*64,MAX_BYTES+1)
    g=Fixture();g.commit(g.write("A",17));old,pold=encode_archive(g.j.audit(expected_head=g.j.head),expected_head=g.j.head)
    with pytest.raises(ValueError):decode_archive(old,expected_pin=replace(pold,journal_head=pin.journal_head))


def test_atomic_no_replace_symlink_and_injected_failure(tmp_path,monkeypatch):
    f,audit=frozen_history();path=tmp_path/"history.json";raw,pin=encode_archive(audit,expected_head=audit.head)
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):publish_archive(path,audit,expected_head=audit.head)
    assert path.read_bytes()==b"existing"
    symlink=tmp_path/"link.json";symlink.symlink_to(path)
    with pytest.raises(FileExistsError):publish_archive(symlink,audit,expected_head=audit.head)
    with pytest.raises(OSError):load_archive(symlink,expected_pin=pin)
    fresh=tmp_path/"fresh.json"
    def fail_link(*args,**kwargs):raise OSError("injected link failure")
    with monkeypatch.context() as m:
        m.setattr(os,"link",fail_link)
        with pytest.raises(OSError):publish_archive(fresh,audit,expected_head=audit.head)
    assert not fresh.exists() and not list(tmp_path.glob(".lane-archive-*"))
    assert publish_archive(fresh,audit,expected_head=audit.head)==pin
    assert load_archive(fresh,expected_pin=pin).audit==audit


def test_regular_file_size_and_fsync_failure_before_publication(tmp_path,monkeypatch):
    f,audit=frozen_history();p=tmp_path/"history.json";raw,pin=encode_archive(audit,expected_head=audit.head)
    def fail(*args):raise OSError("injected fsync")
    with monkeypatch.context() as m:
        m.setattr(os,"fsync",fail)
        with pytest.raises(OSError):publish_archive(p,audit,expected_head=audit.head)
    assert not p.exists() and not list(tmp_path.glob(".lane-archive-*"))
    os.mkfifo(p)
    with pytest.raises(ValueError):load_archive(p,expected_pin=pin)
    p.unlink();p.write_bytes(raw+b"x")
    with pytest.raises(ValueError):load_archive(p,expected_pin=pin)


def test_separate_interpreter_restore_using_out_of_band_pin(tmp_path):
    f,audit=frozen_history();p=tmp_path/"history.json";pin=publish_archive(p,audit,expected_head=audit.head)
    code='''import json,sys
from dataclasses import asdict
from tools.probes.deep_research.native_knowledge_archive import ArchivePin,load_archive
p=ArchivePin(**json.loads(sys.argv[2]))
r=load_archive(sys.argv[1],expected_pin=p)
print(json.dumps(asdict(r.project(("instrument","calibration","lab"),valid_at=5,known_at=3,expected_pin=p)),sort_keys=True))
'''
    got=subprocess.check_output([sys.executable,"-c",code,str(p),json.dumps(asdict(pin))],text=True)
    assert json.loads(got)==json.loads(json.dumps(asdict(f.project(5,3))))


def test_independent_later_observation_matches_but_never_issues_ids():
    f=Fixture();a,=f.commit(f.write("A",17))
    raw,pin=encode_archive(f.j.audit(expected_head=f.j.head),expected_head=f.j.head)
    h=decode_archive(raw,expected_pin=pin)
    same,q,rr=f.qualify(0)
    assert compare_fresh_observations(h,f.j,q,rr,same,expected_pin=pin).status=="same_journal"
    g=Fixture();b,=g.commit(fresh_for(g,a))
    live,q,rr=g.qualify(0)
    before=data_sha256(export_runtime_tree(g.h)); rng=torch.get_rng_state().clone()
    r=compare_fresh_observations(h,g.j,q,rr,live,expected_pin=pin)
    assert r.status=="matching_fresh_observations" and r.matching_versions==((a.version_sha256,b.version_sha256),)
    assert not r.execution_permitted and not hasattr(r,"eligible_ids")
    assert validate_reobservation(h,g.j,q,rr,live,r,expected_pin=pin)
    assert data_sha256(export_runtime_tree(g.h))==before and torch.equal(rng,torch.get_rng_state())
    with pytest.raises(ValueError):validate_reobservation(h,g.j,q,rr,live,replace(r,status="forged"),expected_pin=pin)
    g.write("other",55,key=OTHER)
    with pytest.raises(ValueError):validate_reobservation(h,g.j,q,rr,live,r,expected_pin=pin)


@pytest.mark.parametrize("kind,expected",[
    ("same_step","reused_or_contested_chronology"),
    ("incompatible_gap","reused_or_contested_chronology"),
    ("value_changed","source_set_or_content_changed"),
    ("source_changed","source_set_or_content_changed"),
    ("interval_changed","source_set_or_content_changed"),
])
def test_fresh_comparison_refuses_same_chronology_or_different_claim(kind,expected):
    f=Fixture();a,=f.commit(f.write("A",17))
    raw,pin=encode_archive(f.j.audit(expected_head=f.j.head),expected_head=f.j.head);h=decode_archive(raw,expected_pin=pin)
    kwargs={
        "same_step":{"step":0,"tick":a.binding.observed_tick},
        "incompatible_gap":{"step":2,"tick":a.binding.observed_tick+2},
        "value_changed":{"value":19},
        "source_changed":{"source_sha":"b"*64},
        "interval_changed":{"end":7},
    }[kind]
    g=Fixture();g.commit(fresh_for(g,a,**kwargs));live,q,rr=g.qualify(0)
    r=compare_fresh_observations(h,g.j,q,rr,live,expected_pin=pin)
    assert r.status==expected and r.matching_versions==()


def test_conflict_and_missing_source_not_requalified():
    f=Fixture();a,=f.commit(f.write("A",17));b,=f.commit(f.write("B",18))
    raw,pin=encode_archive(f.j.audit(expected_head=f.j.head),expected_head=f.j.head);h=decode_archive(raw,expected_pin=pin)
    g=Fixture();g.commit(fresh_for(g,a));live,q,rr=g.qualify(0)
    assert compare_fresh_observations(h,g.j,q,rr,live,expected_pin=pin).status=="historical_not_agreement"
    c,=f.commit(f.write("B",17,previous=b.version_sha256))
    raw,pin=encode_archive(f.j.audit(expected_head=f.j.head),expected_head=f.j.head);h=decode_archive(raw,expected_pin=pin)
    assert compare_fresh_observations(h,g.j,q,rr,live,expected_pin=pin).status=="source_set_or_content_changed"
    g.commit(fresh_for(g,c))
    full,q,rr=g.qualify(1,k=1)
    assert compare_fresh_observations(h,g.j,q,rr,full,expected_pin=pin).status=="live_not_eligible"


def test_process_death_before_and_after_atomic_link(tmp_path):
    # Process exit, not actual power-loss emulation. The expected pin lives
    # with the parent; the interrupted child cannot fabricate a replacement.
    from tools.probes.deep_research.native_knowledge_journal import JournalAudit
    a=JournalAudit("a"*64,"a"*64,0,())
    raw,pin=encode_archive(a,expected_head=a.head)
    code='''import os,sys
from tools.probes.deep_research.native_knowledge_journal import JournalAudit
from tools.probes.deep_research.native_knowledge_archive import publish_archive
real=os.link
def interrupted(*args,**kwargs):
    if sys.argv[2]=="after":real(*args,**kwargs)
    os._exit(37)
os.link=interrupted
h="a"*64
publish_archive(sys.argv[1],JournalAudit(h,h,0,()),expected_head=h)
'''
    p=tmp_path/"before.json"
    assert subprocess.run([sys.executable,"-c",code,str(p),"before"]).returncode==37
    assert not p.exists()
    p=tmp_path/"after.json"
    assert subprocess.run([sys.executable,"-c",code,str(p),"after"]).returncode==37
    assert p.read_bytes()==raw and load_archive(p,expected_pin=pin).audit==a
    # Interrupted process may leave orphan private temp names. A loader only
    # opens the requested final path and never discovers or adopts temp files.
    assert len(list(tmp_path.glob(".lane-archive-*.tmp")))==2


def test_competing_publishers_never_overwrite_final_name(tmp_path):
    from tools.probes.deep_research.native_knowledge_journal import JournalAudit
    p=tmp_path/"race.json"
    code='''import sys
from tools.probes.deep_research.native_knowledge_journal import JournalAudit
from tools.probes.deep_research.native_knowledge_archive import publish_archive
h=sys.argv[2]*64
try: publish_archive(sys.argv[1],JournalAudit(h,h,0,()),expected_head=h)
except FileExistsError: sys.exit(12)
'''
    children=[subprocess.Popen([sys.executable,"-c",code,str(p),s]) for s in ("a","b")]
    statuses=[proc.wait(timeout=45) for proc in children]
    assert sorted(statuses)==[0,12]
    winner=("a","b")[statuses.index(0)]*64
    a=JournalAudit(winner,winner,0,())
    raw,pin=encode_archive(a,expected_head=winner)
    assert p.read_bytes()==raw and load_archive(p,expected_pin=pin).audit==a
    assert not list(tmp_path.glob(".lane-archive-*.tmp"))
