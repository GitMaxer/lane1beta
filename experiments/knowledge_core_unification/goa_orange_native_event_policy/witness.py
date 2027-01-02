"""N15 prospective counterfactual source-lane event selection on live stock."""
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
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .policy import compare_source_admission,refuse_role_window_admission

PAIRS=((28461,14111),(28463,14113))


def training(owner,bank,m,q,stock_lesson,key):
    q.validate(m);h,_=carrier(m,q.address,bank.layout)
    with n4.n2.observed_physics(owner)as (_,raw):
        with owner.native_knowledge_session(bank,h,mode='observe',budget=2)as session:row=stock_lesson()
    before=bank.fingerprint();clock=int(owner.chemistry.tick)
    policy=compare_source_admission(session,raw,m,q)
    assert bank.fingerprint()==before and int(owner.chemistry.tick)==clock and not policy.actual_admission_performed
    q.validate(m)
    # Deliberately perform original stock event acquisition, NOT the
    # counterfactual choice. This comparison never updates event provenance.
    status=session.learn_observed(key)if row['updates']else 'native_no_update';actual=None
    if status=='acquired':
        p=next(p for p in bank.pages if p.key==key);actual=p.event
        assert actual==policy.stock_event and p.code.fingerprint==h.fingerprint
    return dict(status=status,policy=asdict(policy),physical_ticks=row['ticks'],actual_stock_page_event=actual,stock_commit_unchanged=True,policy_ticks=0)


def frozen(owner,bank,m,q,key,budget):
    q.validate(m);h,_=carrier(m,q.address,bank.layout);before=capture_native_checkpoint(owner);bank_pin=bank.fingerprint()
    with owner.native_knowledge_session(bank,h,mode='observe',budget=budget)as session:row=n4.score_read(owner,key)
    policy=compare_source_admission(session,row['frames'],m,q)
    assert capture_native_checkpoint(owner)==before and bank.fingerprint()==bank_pin
    return dict(policy=asdict(policy),physical_ticks=row['ticks'],budget=budget,stock_commit_performed=False,checkpoint_exact=True,policy_ticks=0,actual_zap_zones=[x['active']for x in session.windows])


def run_pair(source_seed,native_seed,root):
    body,m,states,a,b,qa,qb=setup_external(source_seed);ha,_=carrier(m,qa.address,Layout());hb,_=carrier(m,qb.address,Layout());assert ha.fingerprint!=hb.fingerprint
    owner=n4.setup(native_seed,root);bank=NativeKnowledgeCore(2,ha.layout,capacity=2);v=CoordinateView(owner,bank);ad=NKB2GeometryPort(owner,bank,v)
    try:
        schedule=n4.schedule(native_seed);wave,_,key=next(schedule);mapping=n4.mapping_for(native_seed)
        stock=lambda:n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
        empty=training(owner,bank,m,qa,stock,'input-0');ticks=empty['physical_ticks'];report=dict(source_seed=source_seed,native_seed=native_seed,empty=empty,physical_ticks=ticks)
        if empty['status']!='acquired':return report
        page=bank.pages[0];report['initial_page_zone']=page.zone
        foreign=KnowledgeBody('measurement-foreign',[a,b,'sensor'],{'sense':EXTERNAL_ROLES});record(foreign,'obs-'+a,a,states[a]);record(foreign,'obs-'+b,b,states[b]);fm=Memory.acquire(foreign,('sense',),width=m.width,seed=m.seed)
        fq=QualifiedPacket.issue(fm,qa.address);fh,_=carrier(fm,fq.address,bank.layout);assert fh.fingerprint==ha.fingerprint and fq.owner!=qa.owner
        report['foreign_same_h']=dict(same_carrier=True,independent_owner=True,original_packet_foreign_refused=refused(lambda:qa.validate(fm)))
        # Two ordinary frozen reads in fixed stock ZAP budgets2 and1. Budget1
        # does not force a zone: tests possible natural refusal with no source
        # fallback while retaining exact prior Page observation lanes.
        for budget in(2,1):
            x=frozen(owner,bank,fm,fq,key,budget);report[f'foreign_same_h_budget{budget}']=x;ticks+=x['physical_ticks']
        wave,_,key=next(schedule);second=training(owner,bank,m,qb,stock,'input-1');report['new_distinct_overlap']=second;ticks+=second['physical_ticks'];report['physical_ticks']=ticks
        if second['status']!='acquired':return report
        assert len(bank.pages)==2
        before=capture_native_checkpoint(owner);bank_pin=bank.fingerprint()
        mixed=v.compose(v.address('input-0','object'),v.address('input-1','relation'),v.address('input-0','context'))
        with ad.open(mixed,mode='observe',budget=2,record_dendrites=False)as windows:row=n4.score_read(owner,key)
        policy=refuse_role_window_admission(v,mixed,windows,row['frames'])
        assert capture_native_checkpoint(owner)==before and bank.fingerprint()==bank_pin
        report['mixed_role_read']=dict(policy=asdict(policy),physical_ticks=row['ticks'],checkpoint_exact=True,stock_commit_performed=False,policy_ticks=0);report['physical_ticks']+=row['ticks']
        return report
    finally:owner.close()


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as d:
        root=n4._root(d);rows=[run_pair(a,b,root)for a,b in PAIRS]
    return dict(rows=rows,physical_ticks=sum(r['physical_ticks']for r in rows),actual_admission_performed=False,execution_permitted=False,semantic_witness=False,joined_authority=False)


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
