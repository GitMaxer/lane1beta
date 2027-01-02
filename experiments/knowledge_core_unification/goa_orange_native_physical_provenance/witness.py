"""N14 fixed actual observe stock traces, independent raw frame capture."""
from dataclasses import asdict
import json,tempfile
import torch
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external,refused
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import record,ROLES as EXTERNAL_ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .audit import audit_session,audit_role_windows

PAIRS=((28461,14011),(28463,14013))


def serial(x):return {**x,'observations':[asdict(a)for a in x['observations']]}


def train_source(owner,bank,m,q,stock_lesson,key):
    q.validate(m);h,_=carrier(m,q.address,bank.layout)
    with n4.n2.observed_physics(owner)as (_,raw):
        with owner.native_knowledge_session(bank,h,mode='observe',budget=2)as session:row=stock_lesson()
    x=audit_session(session,raw);q.validate(m)
    # Audit is read-only and cannot choose a different source event. Compare
    # actual stock-acquired Page.event to stock order predicted by audit.
    status=session.learn_observed(key)if row['updates']else 'native_no_update';chosen=None
    if status=='acquired':
        p=next(p for p in bank.pages if p.key==key);assert p.event==x['selected_event'] and p.code.fingerprint==h.fingerprint
        chosen=next(a for a in x['observations']if a.event_key==p.event)
    return dict(status=status,physical_ticks=row['ticks'],audit=serial(x),actual_chosen=asdict(chosen)if chosen else None,raw_frame_count=len(raw))


def read_existing(owner,bank,h,key):
    before=capture_native_checkpoint(owner);bank_pin=bank.fingerprint()
    with owner.native_knowledge_session(bank,h,mode='observe',budget=2)as session:row=n4.score_read(owner,key)
    audit=audit_session(session,row['frames'])
    assert capture_native_checkpoint(owner)==before and bank.fingerprint()==bank_pin
    return dict(physical_ticks=row['ticks'],audit=serial(audit),checkpoint_exact=True,raw_frame_count=len(row['frames']))


def run_pair(source_seed,native_seed,root):
    body,m,states,a,b,qa,qb=setup_external(source_seed);ha,_=carrier(m,qa.address,Layout());hb,_=carrier(m,qb.address,Layout());assert ha.fingerprint!=hb.fingerprint
    owner=n4.setup(native_seed,root);bank=NativeKnowledgeCore(2,ha.layout,capacity=2);v=CoordinateView(owner,bank);ad=NKB2GeometryPort(owner,bank,v)
    try:
        schedule=n4.schedule(native_seed);wave,_,key=next(schedule);mapping=n4.mapping_for(native_seed)
        stock=lambda:n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
        empty=train_source(owner,bank,m,qa,stock,'input-0');ticks=empty['physical_ticks'];report=dict(source_seed=source_seed,native_seed=native_seed,empty=empty,physical_ticks=ticks)
        if empty['status']!='acquired':return report
        assert empty['actual_chosen']['source_lane_consistent']
        # Same h external owner remains independently valid but cannot establish
        # old native acquisition truth, and a read from existing Page does not
        # mint new source authority. One actual frozen read, no new lesson.
        foreign=KnowledgeBody('measurement-foreign',[a,b,'sensor'],{'sense':EXTERNAL_ROLES});record(foreign,'obs-'+a,a,states[a]);record(foreign,'obs-'+b,b,states[b]);fm=Memory.acquire(foreign,('sense',),width=m.width,seed=m.seed)
        fq=QualifiedPacket.issue(fm,qa.address);fh,_=carrier(fm,fq.address,bank.layout);assert fh.fingerprint==ha.fingerprint and fq.owner!=qa.owner
        report['foreign_same_h']=dict(same_carrier=True,independent_owner=True,original_packet_foreign_refusal=refused(lambda:qa.validate(fm)),same_geometry_not_shared_authority=True)
        same=read_existing(owner,bank,fh,key);report['existing_same_h_foreign_input_read']=same;ticks+=same['physical_ticks']
        wave,_,key=next(schedule);second=train_source(owner,bank,m,qb,stock,'input-1');report['new_distinct_overlap']=second;ticks+=second['physical_ticks']
        report['physical_ticks']=ticks
        if second['status']!='acquired':return report
        assert len(bank.pages)==2
        # Actual mixed role-addressed observe-only read. Public role API exposes
        # window rows, not Session.events; report only actual role-frame joins.
        before=capture_native_checkpoint(owner);bank_pin=bank.fingerprint()
        mixed=v.compose(v.address('input-0','object'),v.address('input-1','relation'),v.address('input-0','context'))
        with ad.open(mixed,mode='observe',budget=2,record_dendrites=False)as windows:row=n4.score_read(owner,key)
        result=audit_role_windows(v,mixed,windows,row['frames']);assert capture_native_checkpoint(owner)==before and bank.fingerprint()==bank_pin
        report['mixed_role_read']=dict(physical_ticks=row['ticks'],audit=result,checkpoint_exact=True);report['physical_ticks']+=row['ticks']
        return report
    finally:owner.close()


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as d:
        root=n4._root(d);rows=[run_pair(a,b,root)for a,b in PAIRS]
    return dict(rows=rows,physical_ticks=sum(r['physical_ticks']for r in rows),execution_permitted=False,semantic_witness=False,joined_authority=False)


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
