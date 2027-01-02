"""N13 fixed known source-only observations; no active exposure/readout."""
from dataclasses import asdict
import json,tempfile
import numpy as np
import torch
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external,refused
from experiments.knowledge_core_unification.goa_orange_native_transport_receipt.receipt import TransportCoordinator
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.goa_orange_reading.reading import LocalReadingSession
from experiments.knowledge_core_unification.goa_orange_integration.native_conjunctive import select_same_page
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.hkb.bound_world import record,ROLES as EXTERNAL_ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from .selection import observe_selection

PAIRS=((28461,13911,0),(28463,13913,1))


def read_inputs(adapter,h,*,limit=None):
    owner,b=adapter.owner,adapter.bank;chem=owner.chemistry
    energy=np.clip(n4.n2._array(chem.zone_atp*(1-chem.zone_ado)),0.,1.);rec=[]
    for z in range(b.zones):
        v=getattr(owner.moe_cortex,'_last_col_spikes',{}).get(z);rec.append(float((v!=0).float().mean())if v is not None and v.numel()else 0.)
    chem_state=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0.,1.))for k in('ach','ne','da','ht'))
    act=b.plan(h,energy,rec,chem_state,b.zones,adaptive=False);reader=LocalReadingSession(b)
    results=tuple(reader.read(h,act,active=(i,),threshold=.2,limit=limit)for i in range(3))
    return act,reader,results


def run_pair(source_seed,native_seed,which,root,*,grow=False):
    body,m,states,a,b,qa,qb=setup_external(source_seed)
    if which:a,b,qa,qb=b,a,qb,qa
    h,_=carrier(m,qa.address,Layout());h_wrong,_=carrier(m,qb.address,Layout());assert h.fingerprint!=h_wrong.fingerprint
    owner=n4.setup(native_seed,root);bank=NativeKnowledgeCore(2,h.layout,capacity=2);v=CoordinateView(owner,bank);ad=NKB2GeometryPort(owner,bank,v)
    try:
        c=TransportCoordinator(m,owner,bank,v);schedule=n4.schedule(native_seed);wave,_,key=next(schedule);mapping=n4.mapping_for(native_seed)
        train=lambda:n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
        r=c.acquire(qa,'input-0',train);before=capture_native_checkpoint(owner);bank_pin=bank.fingerprint();clock=int(owner.chemistry.tick)
        act,reader,rr=read_inputs(ad,h);sel=observe_selection(c,(r,),m,qa,ad,reader,rr,activation=act,roles=ROLES)
        assert sel.status=='input_transport_candidate_only'and sel.role_refs==r.native_roles and sel.acquired_event==r.event_key and sel.acquisition_frame_join==r.frame_join_sha
        assert not sel.execution_permitted and not sel.joined_authority and not sel.semantic_witness
        stock,calls=bank.recall(h,act,limit=2,threshold=.2);assert stock and stock[0].page.event==r.event_key
        wrong_act,wrong_reader,wrong_rr=read_inputs(ad,h_wrong);wrong_stock=select_same_page(ad,wrong_reader,wrong_rr,activation=wrong_act)
        fail={}
        invoke=lambda *,memory=m,q=qa,adapter=ad,read=reader,results=rr,activation=act,roles=ROLES,inventory=(r,):observe_selection(c,inventory,memory,q,adapter,read,results,activation=activation,roles=roles)
        fail['wrong_current_packet']=refused(lambda:invoke(q=qb))
        fail['wrong_current_geometry']=refused(lambda:invoke(read=wrong_reader,results=wrong_rr,activation=wrong_act))
        fail['mixed_role_origins']=refused(lambda:invoke(results=(rr[0],wrong_rr[1],rr[2])))
        fail['missing_role']=refused(lambda:invoke(roles=ROLES[:2]))
        fail['duplicated_inventory']=refused(lambda:invoke(inventory=(r,r)))
        narrow_act,narrow_reader,narrow_rr=read_inputs(ad,h,limit=1)
        # G16 may certify complete singleton set despite limit=1; this is a
        # true singleton and not a truncated multi-page result.
        singleton=invoke(read=narrow_reader,results=narrow_rr,activation=narrow_act)
        assert singleton.status=='input_transport_candidate_only'
        foreign=KnowledgeBody('measurement-foreign',[a,b,'sensor'],{'sense':EXTERNAL_ROLES})
        record(foreign,'obs-'+a,a,states[a]);record(foreign,'obs-'+b,b,states[b]);fm=Memory.acquire(foreign,('sense',),width=m.width,seed=m.seed)
        fq=QualifiedPacket.issue(fm,qa.address);fh,_=carrier(fm,fq.address,bank.layout);assert fh.fingerprint==h.fingerprint and fq.owner!=qa.owner
        f_act,f_reader,f_rr=read_inputs(ad,fh);fsel=select_same_page(ad,f_reader,f_rr,activation=f_act);assert fsel.prepared is not None and fsel.prepared.lease.addresses==tuple(v.address('input-0',role)for role in ROLES)
        fail['foreign_exact_geometry']=refused(lambda:invoke(memory=fm,q=fq,read=f_reader,results=f_rr,activation=f_act))
        restored=NativeKnowledgeCore.from_state(bank.state());rv=CoordinateView(owner,restored);ra=NKB2GeometryPort(owner,restored,rv);ract,rreader,rrr=read_inputs(ra,h)
        fail['native_restored_same_geometry']=refused(lambda:invoke(adapter=ra,read=rreader,results=rrr,activation=ract))
        assert capture_native_checkpoint(owner)==before and bank.fingerprint()==bank_pin and int(owner.chemistry.tick)==clock
        report=dict(source_seed=source_seed,native_seed=native_seed,source_address=qa.address,source_read=asdict(sel),physical_ticks=r.physical_ticks,zero_dose_rows=r.zero_dose_rows,selection_physical_ticks=0,exact_checkpoint_parity=True,stock_page_match=True,stock_rank=stock[0].score*stock[0].weight,stock_operator_calls=calls,threshold_sets=[x.complete_threshold_set for x in rr],candidate_joint_rank=sel.candidate_joint_rank,stock_wrong_source_geometry_status=wrong_stock.status,foreign_stock_geometry_candidate=True,refusals=fail)
        if grow:
            # Prospectively try one ordinary next lesson with explicit second
            # validated packet. N12 itself is one-shot: no automatic receipt
            # extension or provenance grant after this bank revision.
            qb.validate(m);wave,_,key=next(schedule)
            with owner.native_knowledge_session(bank,h_wrong,mode='observe',budget=2)as session:
                row=n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
            doses=[d for w in session.windows for d in w['deliveries']]
            assert all(d['dose']==0 and d['base']==d['afferent']for d in doses)
            qb.validate(m);status=session.learn_observed('input-1')if row['updates']else 'native_no_update';report['physical_ticks']+=row['ticks'];report['growth']=dict(status=status,physical_ticks=row['ticks'],zero_dose_rows=len(doses),pages=len(bank.pages))
            if status=='acquired':
                assert len(bank.pages)==2
                event=next(e for _,e in session.events if e.key==bank.pages[1].event)
                report['growth']['event']=asdict(event)
                joins=[(d,f)for w in session.windows for d in w['deliveries']for f in w['frames']if d['tick']==event.tick and d['zone']==event.zone and f['tick']==event.tick and event.zone in f['active']]
                assert len(joins)==1
                delivery,frame=joins[0];report['growth']['event_delivery']=delivery;report['growth']['event_frame']=frame
                report['growth']['source_carrier_exact']=bank.pages[1].code.fingerprint==h_wrong.fingerprint
                report['growth']['old_independent_role_lease_current']=v.validate(v.compose(*(v.address('input-0',role)for role in ROLES))).fingerprint==h.fingerprint
                report['growth']['new_independent_role_lease_current']=v.validate(v.compose(*(v.address('input-1',role)for role in ROLES))).fingerprint==h_wrong.fingerprint
                mixed=v.compose(v.address('input-0','object'),v.address('input-1','relation'),v.address('input-0','context'));v.validate(mixed)
                report['growth']['native_mixed_lease_valid']=True
                act2,reader2,rr2=read_inputs(ad,h)
                stock2=select_same_page(ad,reader2,rr2,activation=act2);report['growth']['current_stock_geometry_status']=stock2.status
                act3,reader3,rr3=read_inputs(ad,h_wrong);stock3=select_same_page(ad,reader3,rr3,activation=act3)
                report['growth']['second_stock_geometry_status']=stock3.status
                report['growth']['both_stock_select_exact_page']=all(x.prepared is not None and {p.key for p in x.prepared.role_pins}=={key}for x,key in ((stock2,'input-0'),(stock3,'input-1')))
                fail['new_packet_without_current_own_receipt']=refused(lambda:invoke(q=qb,read=reader3,results=rr3,activation=act3))
                fail['old_observation_after_native_growth']=refused(lambda:invoke(read=reader2,results=rr2,activation=act2))
                fail['mixed_inventory_without_two_current_receipts']=refused(lambda:invoke(read=reader2,results=rr2,activation=act2,inventory=(r,mixed)))
            return report
        # External source-only revision & revoke, with independent native
        # local geometry still live. The selection has no write or tick.
        record(body,'obs-'+a,a,states[a],revision=1);m2=m.refresh();q1=QualifiedPacket.issue(m2,qa.address);h1,_=carrier(m2,q1.address,bank.layout);assert h1.fingerprint==h.fingerprint and q1.pins!=qa.pins
        fail['stale_original_after_same_value_change']=refused(lambda:invoke())
        fail['new_proof_same_geometry']=refused(lambda:invoke(memory=m2,q=q1))
        changed={k:tuple(v[i]for i in(1,2,0))for k,v in states[a].items()};receipts=record(body,'obs-'+a,a,changed,revision=2);m3=m2.refresh();q2=QualifiedPacket.issue(m3,qa.address);h2,_=carrier(m3,q2.address,bank.layout);assert h2.fingerprint!=h.fingerprint
        fail['new_relation_source']=refused(lambda:invoke(memory=m3,q=q2))
        for item in receipts:body.revoke(item)
        fail['revoked_original_scope']=refused(lambda:invoke())
        assert v.validate(v.compose(*(v.address('input-0',role)for role in ROLES))).fingerprint==h.fingerprint
        assert capture_native_checkpoint(owner)==before and bank.fingerprint()==bank_pin and int(owner.chemistry.tick)==clock
        report['native_lease_valid_after_external_revocation']=True;return report
    finally:owner.close()


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as d:
        root=n4._root(d);rows=[run_pair(a,b,i,root)for a,b,i in PAIRS];growth=run_pair(28461,13917,0,root,grow=True)
    return dict(rows=rows,growth=growth,physical_ticks=sum(r['physical_ticks']for r in rows)+growth['physical_ticks'],execution_permitted=False,semantic_witness=False,joined_authority=False)


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
