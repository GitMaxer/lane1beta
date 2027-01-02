"""Fixed N12 transport-only witnesses. New independent native owners."""
from dataclasses import asdict,replace
import json,tempfile
import torch
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external,refused
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.hkb.bound_world import record,ROLES as EXTERNAL_ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from .receipt import TransportCoordinator

PAIRS=((28461,13811),(28463,13813))


def run_pair(source_seed,native_seed,root,*,mutate_during_lesson=False):
    body,m,states,a,b,q,qb=setup_external(source_seed)
    h,_=carrier(m,q.address,Layout())
    owner=n4.setup(native_seed,root);bank=NativeKnowledgeCore(2,h.layout,capacity=2);v=CoordinateView(owner,bank)
    try:
        c=TransportCoordinator(m,owner,bank,v);wave,_,key=next(n4.schedule(native_seed));mapping=n4.mapping_for(native_seed)
        called=[]
        def stock_lesson():
            row=n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A');called.append(row['ticks'])
            if mutate_during_lesson:record(body,'obs-'+a,a,states[a],revision=1)
            return row
        if mutate_during_lesson:
            bad=refused(lambda:c.acquire(q,'transport-0',stock_lesson))
            assert not bank.pages and c._receipt is None
            assert 'stale' in bad or 'altered' in bad
            return dict(status='mid_request_stale_refused',physical_ticks=sum(called),failure=bad,no_acquired_page=True)
        r=c.acquire(q,'transport-0',stock_lesson);assert c.validate(r,m,q,owner,bank,v)is r
        assert not r.semantic_witness and not r.joined_authority and not r.execution_permitted
        p=bank.pages[0];lease=v.compose(*(v.address(p.key,role)for role in ROLES));before=bank.fingerprint()
        assert v.validate(lease).fingerprint==h.fingerprint
        fail={}
        fail['altered_receipt']=refused(lambda:c.validate(replace(r,event_tick=r.event_tick+1),m,q,owner,bank,v))
        fail['restated_equal_receipt']=refused(lambda:c.validate(replace(r),m,q,owner,bank,v))
        fail['altered_external_packet']=refused(lambda:c.validate(r,m,replace(q,pins=q.pins[:1]),owner,bank,v))
        fail['repeat_acquisition']=refused(lambda:c.acquire(q,'new-key',stock_lesson))
        assert len(called)==1
        foreign=KnowledgeBody('measurement-foreign',[a,b,'sensor'],{'sense':EXTERNAL_ROLES})
        record(foreign,'obs-'+a,a,states[a]);record(foreign,'obs-'+b,b,states[b]);fm=Memory.acquire(foreign,('sense',),width=m.width,seed=m.seed)
        fq=QualifiedPacket.issue(fm,q.address);fh,fp=carrier(fm,fq.address,bank.layout)
        assert fh.fingerprint==h.fingerprint and fq.owner!=q.owner
        fail['foreign_same_carrier']=refused(lambda:c.validate(r,fm,fq,owner,bank,v))
        restored=NativeKnowledgeCore.from_state(bank.state());rv=CoordinateView(owner,restored);fresh=rv.compose(*(rv.address(p.key,role)for role in ROLES))
        assert rv.validate(fresh).fingerprint==h.fingerprint and restored.fingerprint()==before
        fail['cold_restore']=refused(lambda:c.validate(r,m,q,owner,restored,rv))
        # Same-value external source proof changes, then real relation change,
        # then revoke. No additional native dose or training. Old native lease
        # remains independently valid for local geometry; sidecar stays stale.
        record(body,'obs-'+a,a,states[a],revision=1);m2=m.refresh();q1=QualifiedPacket.issue(m2,q.address);h1,_=carrier(m2,q1.address,bank.layout)
        assert q1.pins!=q.pins and q1.packet.source_pin!=q.packet.source_pin and h1.fingerprint==h.fingerprint
        fail['old_external_after_proof_change']=refused(lambda:c.validate(r,m,q,owner,bank,v))
        fail['new_proof_same_carrier']=refused(lambda:c.validate(r,m2,q1,owner,bank,v))
        assert v.validate(lease).fingerprint==h.fingerprint
        changed={k:tuple(v[i]for i in(1,2,0))for k,v in states[a].items()};receipts=record(body,'obs-'+a,a,changed,revision=2);m3=m2.refresh();q2=QualifiedPacket.issue(m3,q.address);h2,_=carrier(m3,q2.address,bank.layout)
        assert h2.fingerprint!=h.fingerprint
        fail['new_relation_carrier']=refused(lambda:c.validate(r,m3,q2,owner,bank,v))
        other=QualifiedPacket.issue(m3,qb.address);assert other.pins==qb.pins
        for item in receipts:body.revoke(item)
        fail['revoked_issue']=refused(lambda:QualifiedPacket.issue(m3.refresh(),q.address))
        fail['revoked_original_scope']=refused(lambda:c.validate(r,m,q,owner,bank,v))
        assert v.validate(lease).fingerprint==h.fingerprint and bank.fingerprint()==before
        return dict(status='input_transport_observed',source_seed=source_seed,native_seed=native_seed,receipt=asdict(r),physical_ticks=sum(called),independently_valid_native_after_external_revoke=True,native_bank_unchanged_after_acquisition=True,foreign_same_carrier=True,new_proof_same_carrier=True,new_relation_differs=True,unrelated_pins_unchanged=True,refusals=fail)
    finally:owner.close()


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as d:
        root=n4._root(d);rows=[run_pair(a,b,root)for a,b in PAIRS];negative=run_pair(28461,13817,root,mutate_during_lesson=True)
    return dict(rows=rows,mid_request_change=negative,physical_ticks=sum(r['physical_ticks']for r in rows)+negative['physical_ticks'],execution_permitted=False,semantic_witness=False,joined_authority=False)


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
