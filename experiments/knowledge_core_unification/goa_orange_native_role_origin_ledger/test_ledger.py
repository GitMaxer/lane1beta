import json
from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_native_role_origin_ledger.ledger import ComponentFixtureOwner,ComponentAcquisitionLedger,review_archive,_wire,_sha
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def port(bank):
    owner=ComponentFixtureOwner(bank.zones);return NKB2GeometryPort(owner,bank,CoordinateView(owner,bank))


def fixture(seed=23201,zones=3):
    b=NativeKnowledgeCore(zones,Layout(),capacity=8,seed=seed);r=np.random.default_rng(seed);code=HarmonicCode.from_fields(b.layout,[r.normal(size=d)for d in b.layout.roles]);return port(b),code


def supplied(p,c,t,z=0):
    act=p.bank.plan(c,[float(i==z)for i in range(p.bank.zones)],[0.]*p.bank.zones,[.5]*4,1)
    return act,Event(c.fingerprint,t,z,1,1,.95,True)


def write(ledger,p,key,c,t,z=0,**kw):
    a,e=supplied(p,c,t,z);return ledger.acquire(p,key,c,a,e,**kw)


def test_live_role_origins_only_observed_cas_and_same_value_revision():
    for seed in (23201,23203,23207):
        p,c=fixture(seed);l=ComponentAcquisitionLedger(p,max_entries=8)
        assert write(l,p,'p0',c,10)
        base=l.current(p,'p0');o=base['origins'];assert [x['component_tick_label']for x in o]==[10]*3
        assert all(x['record_kind']=='observed_component_acquire_only'and not x['source_authenticated']and x['physical_clock_incarnation'] is None for x in o)
        # Same numeric tick distinct zone and identity remains a separate
        # component event label; no global ordering/time authority.
        assert write(l,p,'p1',c,10,1);separate=l.current(p,'p1');assert separate['page']['event']!=base['page']['event']
        rnd=np.random.default_rng(seed+1);changed=c.replace('object',rnd.normal(size=p.bank.layout.roles[0]))
        assert write(l,p,'p0',changed,20,expected_revision=0,role='object')
        now=l.current(p,'p0');assert now['page']['revision']==1 and [x['component_tick_label']for x in now['origins']]==[20,10,10]
        assert now['origins'][1:]==o[1:]
        assert now['page']['event']!=base['page']['event'] and now['page']['fields'][1:]==base['page']['fields'][1:]
        assert now['origins'][0]['field_sha']!=o[0]['field_sha'] and now['origins'][0]['lane_sha']!=o[0]['lane_sha']
        # same-value source-only role revision still changes *its* observed
        # component record, not another role's origin.
        assert write(l,p,'p0',changed,21,expected_revision=1,role='relation')
        same=l.current(p,'p0');assert [x['component_tick_label']for x in same['origins']]==[20,21,10]
        assert same['origins'][1]['field_sha']==now['origins'][1]['field_sha'] and same['origins'][1]['entry_sha']!=now['origins'][1]['entry_sha']
        assert same['origins'][0]==now['origins'][0] and same['origins'][2]==now['origins'][2] and same['page']['page_sha']==now['page']['page_sha']
        data=l.snapshot(p);review=review_archive(data);assert review['entries']==4 and review['origins']['p0']==same['origins']
        assert not review['live_continuity']and not review['source_authenticated']and not review['execution_permitted']
        clone=NativeKnowledgeCore.from_state(p.bank.state());cold=review_archive(data,cold_bank=clone)
        assert cold['cold_data_match']and cold['origins']==review['origins']and clone._issuer is not p.bank._issuer
        cp=port(clone);fresh=ComponentAcquisitionLedger(cp)
        assert fresh.current(cp,'p0')['origins']==[None]*3 # equality never grants earlier live observation
        with pytest.raises(ValueError):l.current(cp,'p0')


def test_preexisting_page_no_reconstructed_origin_and_unwrapped_mutations_stale():
    p,c=fixture(23211);a,e=supplied(p,c,10);assert p.bank.acquire('p',c,a,e)
    l=ComponentAcquisitionLedger(p);assert l.current(p,'p')['origins']==[None]*3
    # Wrapper first sees only one partial update, cannot backfill history.
    assert write(l,p,'p',c,20,expected_revision=0,role='context')
    row=l.current(p,'p');assert row['origins'][:2]==[None,None]and row['origins'][2]['component_tick_label']==20
    old=l.snapshot(p);a,e=supplied(p,c,21)
    assert p.bank.acquire('p',c,a,e,expected_revision=1,role='object') # unwrapped source write
    with pytest.raises(ValueError):l.current(p,'p')
    with pytest.raises(ValueError):l.snapshot(p)
    assert review_archive(old)['entries']==1
    with pytest.raises(ValueError):review_archive(old,cold_bank=p.bank)
    # ZAP-only learn changes revision/fingerprint but not pages: also stale.
    fresh=ComponentAcquisitionLedger(p);pin=p.bank.pages[0].fingerprint;a,e=supplied(p,c,22);assert p.bank.learn(a,e)
    assert p.bank.pages[0].fingerprint==pin
    with pytest.raises(ValueError):fresh.current(p,'p')
    # View context epoch change independently stales exact owner cut.
    f2=ComponentAcquisitionLedger(p);p.view.remember_context(p.view.address('p','context'),50)
    with pytest.raises(ValueError):f2.snapshot(p)
    # Same bank alternate view cannot substitute even with same owner.
    f3=ComponentAcquisitionLedger(p);other=NKB2GeometryPort(p.owner,p.bank,CoordinateView(p.owner,p.bank))
    with pytest.raises(ValueError):f3.snapshot(other)
    assert f3.current(p,'p')['origins']==[None]*3


def test_stock_refusal_replay_stale_activation_and_bounded_preflight_rollback(monkeypatch):
    p,c=fixture(23213);l=ComponentAcquisitionLedger(p,max_entries=2)
    a,e=supplied(p,c,10);assert l.acquire(p,'p',c,a,e)
    raw=l.snapshot(p);state=p.bank.fingerprint()
    # Real stock false CAS or stale event/activation must leave both source
    # and ledger unchanged; wrapper does not roll back a successful write.
    assert not write(l,p,'p',c,20,expected_revision=99,role='object')
    assert l.snapshot(p)==raw and p.bank.fingerprint()==state
    with pytest.raises(ValueError):l.acquire(p,'p',c,a,e,expected_revision=0,role='object')
    assert l.snapshot(p)==raw and p.bank.fingerprint()==state
    a2,e2=supplied(p,c,10)
    with pytest.raises(ValueError):l.acquire(p,'p',c,a2,e2,expected_revision=0,role='object')
    assert l.snapshot(p)==raw and p.bank.fingerprint()==state
    rnd=np.random.default_rng(1);wrong=c.replace('relation',rnd.normal(size=p.bank.layout.roles[1]));a3,e3=supplied(p,wrong,21)
    with pytest.raises(ValueError):l.acquire(p,'p',wrong,a3,e3,expected_revision=0,role='object')
    assert l.snapshot(p)==raw and p.bank.fingerprint()==state
    assert write(l,p,'p',c,20,expected_revision=0,role='object')
    a4,e4=supplied(p,c,21);raw=l.snapshot(p);state=p.bank.fingerprint()
    orig=NativeKnowledgeCore.acquire;calls=[]
    def counted(self,*args,**kw):calls.append(self);return orig(self,*args,**kw)
    monkeypatch.setattr(NativeKnowledgeCore,'acquire',counted)
    with pytest.raises(MemoryError):l.acquire(p,'p',c,a4,e4,expected_revision=1,role='object')
    assert not calls and l.snapshot(p)==raw and p.bank.fingerprint()==state
    # Byte cap before *first* stock write (header fits, entry doesn't).
    q,code=fixture(23217);small=ComponentAcquisitionLedger(q,max_bytes=1200);start=small.snapshot(q);bank=q.bank.fingerprint();aa,ee=supplied(q,code,10)
    with pytest.raises(MemoryError):small.acquire(q,'p',code,aa,ee)
    assert not calls and small.snapshot(q)==start and q.bank.fingerprint()==bank


def test_structural_archive_replay_detects_corruption_and_no_clock_attestation():
    p,c=fixture(23219);l=ComponentAcquisitionLedger(p);assert write(l,p,'p',c,10);assert write(l,p,'p',c,11,expected_revision=0,role='object')
    raw=l.snapshot(p);doc=json.loads(raw);assert review_archive(raw,cold_bank=NativeKnowledgeCore.from_state(p.bank.state()))['cold_data_match']
    # Corrupted hash chain and unrelated role mutation even if rehashed.
    broken=json.loads(raw);broken['entries'][1]['event']['tick']=99
    with pytest.raises(ValueError):review_archive(_wire(broken))
    broken=json.loads(raw);row=broken['entries'][1];row['after_page']['fields'][1]['field_sha']='0'*64;row['entry_sha']=_sha({k:v for k,v in row.items()if k!='entry_sha'})
    with pytest.raises(ValueError):review_archive(_wire(broken))
    with pytest.raises(ValueError):review_archive(raw+b'\n')
    old,_=fixture(23219)
    with pytest.raises(ValueError):review_archive(raw,cold_bank=old.bank)
    # Caller cannot turn structural archive into live source authority by
    # flipping flags even though page/event values have valid syntax.
    broken=json.loads(raw);broken['source_authenticated']=True
    with pytest.raises(ValueError):review_archive(_wire(broken))
    assert not review_archive(raw)['physical_origin_qualified'] and review_archive(raw)['physical_clock_incarnation'] is None


def test_exact_byte_reservation_and_plausible_rehashed_history_not_authentication(monkeypatch):
    p,c=fixture(23223);l=ComponentAcquisitionLedger(p,max_entries=2,max_bytes=100000)
    assert write(l,p,'p',c,10);log=json.loads(l.snapshot(p));size=len(_wire(log))
    # Header max_bytes is itself serialized; iterate fixed point for its
    # digit width (hashes always fixed-width). Exactly size accepts, size-1
    # fails before stock invocation, not after a committed acquisition.
    for _ in range(3):size=len(_wire(dict(log,header=dict(log['header'],max_bytes=size))))
    q,qc=fixture(23223);edge=ComponentAcquisitionLedger(q,max_entries=2,max_bytes=size)
    assert write(edge,q,'p',qc,10) and len(edge.snapshot(q))==size
    r,rc=fixture(23223);small=ComponentAcquisitionLedger(r,max_entries=2,max_bytes=size-1);old=small.snapshot(r);prior=r.bank.fingerprint()
    original=NativeKnowledgeCore.acquire;calls=[]
    def counted(self,*a,**kw):calls.append(self);return original(self,*a,**kw)
    with monkeypatch.context()as scoped:
        scoped.setattr(NativeKnowledgeCore,'acquire',counted)
        with pytest.raises(MemoryError):write(small,r,'p',rc,10)
    assert not calls and small.snapshot(r)==old and r.bank.fingerprint()==prior
    # A caller-rehashed internally coherent alternate *historical* label
    # can survive structural replay even when final bank data matches, since
    # historical bank fingerprints cannot be recomputed from digest-only
    # records. This is intentionally not an authentication format.
    assert write(l,p,'p',c,11,expected_revision=0,role='object')
    raw=l.snapshot(p);doc=json.loads(raw);e0,e1=doc['entries']
    src=e0['event']['source'];e0['event']['tick']=9;e0['event']['key']=f'9:0:{src}';e0['after_page']['event']=e0['event']['key']
    e0['entry_sha']=_sha({k:v for k,v in e0.items()if k!='entry_sha'})
    e1['before_page']['event']=e0['event']['key'];e1['previous_entry_sha']=e0['entry_sha'];e1['entry_sha']=_sha({k:v for k,v in e1.items()if k!='entry_sha'})
    clone=NativeKnowledgeCore.from_state(p.bank.state());altered=review_archive(_wire(doc),cold_bank=clone)
    assert altered['cold_data_match']and altered['origins']['p'][1]['component_tick_label']==9
    assert review_archive(raw,cold_bank=clone)['origins']['p'][1]['component_tick_label']==10
    assert not altered['live_continuity']and not altered['source_authenticated']and not altered['execution_permitted']
    coldport=port(clone);fresh=ComponentAcquisitionLedger(coldport);assert fresh.current(coldport,'p')['origins']==[None]*3


def test_unexpected_postcommit_mutation_poisons_without_false_rollback(monkeypatch):
    p,c=fixture(23227);l=ComponentAcquisitionLedger(p);orig=NativeKnowledgeCore.acquire
    def surprise(bank,*args,**kw):
        ok=orig(bank,*args,**kw)
        if ok:
            act,event=supplied(p,c,11);assert bank.learn(act,event) # additional unwrapped mutation
        return ok
    monkeypatch.setattr(NativeKnowledgeCore,'acquire',surprise)
    with pytest.raises(ValueError):write(l,p,'p',c,10)
    # The stock mutations actually happened. Diagnostic cannot undo them or
    # claim a successful observed acquisition history after failed invariant.
    assert len(p.bank.pages)==1 and p.bank.revision==2 and l._rows==[] and l._poisoned
    with pytest.raises(ValueError):l.snapshot(p)
