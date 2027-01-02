"""Construct an isolated actual observed native carrier and external proof changes.

The tiny stock prompt is a transport-only diagnostic, NOT the Y575 lexical
source. It deliberately does not mint a binding. Native observe acquisition
sees the public external carrier h; exact geometry still cannot establish
source identity because different current external authorities yield same h.
"""
from dataclasses import asdict,fields
from pathlib import Path
import json,tempfile
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575 import run as y575
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import record,ROLES as EXTERNAL_ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.nkb5_trajectory.authority import qualify_revision
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES,Event,Page,Activation,HarmonicCode
from ziwago.memory.native_knowledge_coordinates import CoordinateView,RoleAddress,CoordinateLease
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .audit import audit_unbound

SOURCE='52a0b6773cca3f05c70d7058e67032457e507909'
PAIRS=((28461,13711),(28463,13713))


def refused(fn):
    try:fn()
    except (ValueError,TypeError)as e:return type(e).__name__+': '+str(e)
    raise AssertionError('stale/foreign/revoked authority unexpectedly admitted')


def schema():
    return {c.__name__:[p.name for p in fields(c)]for c in (QualifiedPacket,HarmonicCode,Event,Page,Activation,RoleAddress,CoordinateLease)}


def setup_external(seed):
    body,m,states,src,_,_=y575.fixture(seed);a,b=[x['id']for x in src];record(body,'obs-'+b,b,states[b]);m=m.refresh();qa=QualifiedPacket.issue(m,y575.key(a));qb=QualifiedPacket.issue(m,y575.key(b));return body,m,states,a,b,qa,qb


def run_pair(source_seed,native_seed,root):
    body,m,states,a,b,q0,qb0=setup_external(source_seed);h0,p0=carrier(m,q0.address,Layout());hb0,pb0=carrier(m,qb0.address,Layout())
    owner=n4.setup(native_seed,root);bank=NativeKnowledgeCore(2,h0.layout,capacity=2);v=CoordinateView(owner,bank);adapter=NKB2GeometryPort(owner,bank,v)
    try:
        # Only the existing ordinary original A lesson. h has no active dose
        # in observe mode; acquisition proves an actual event carrier, not
        # factual semantics of the unrelated tiny lexical fixture.
        wave,_,key=next(n4.schedule(native_seed));mapping=n4.mapping_for(native_seed)
        q0.validate(m)
        with owner.native_knowledge_session(bank,h0,mode='observe',budget=2)as session:
            row=n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
        doses=[d for w in session.windows for d in w['deliveries']]
        assert all(d['dose']==0 and d['base']==d['afferent']for d in doses)
        q0.validate(m);status=session.learn_observed('diagnostic-carrier-0')if row['updates']else 'native_no_update'
        if status!='acquired':return dict(source_seed=source_seed,native_seed=native_seed,status=status,physical_ticks=row['ticks'],events=[asdict(e)for _,e in session.events])
        page=bank.pages[0];event=next(e for _,e in session.events if e.key==page.event)
        assert event.source==h0.fingerprint==page.code.fingerprint and event.spikes>0 and event.mesh_tags>0 and event.local_delivery
        lease=v.compose(*(v.address(page.key,r)for r in ROLES));before=bank.fingerprint();baseline=audit_unbound(m,q0,adapter,lease);assert baseline.geometry_equal and not baseline.joined_authority
        state=bank.state();page_fields=sorted(state['pages'][0]);native_local_revision=page.revision
        # Independent actual foreign source authority with same address+field.
        foreign=KnowledgeBody('measurement-foreign',[a,b,'sensor'],{'sense':EXTERNAL_ROLES})
        record(foreign,'obs-'+a,a,states[a]);record(foreign,'obs-'+b,b,states[b]);fm=Memory.acquire(foreign,('sense',),width=m.width,seed=m.seed)
        fq=QualifiedPacket.issue(fm,q0.address);fh,fp=carrier(fm,fq.address,bank.layout);assert fq.owner!=q0.owner and fp['proof']!=p0['proof']and fh.fingerprint==h0.fingerprint
        foreign_refused=refused(lambda:q0.validate(fm));foreign_obs=audit_unbound(fm,fq,adapter,lease);assert foreign_obs.geometry_equal and not foreign_obs.joined_authority
        # Proof-only source revision: both groups use actual same values.
        same_receipts=record(body,'obs-'+a,a,states[a],revision=1);m2=m.refresh();q1=QualifiedPacket.issue(m2,q0.address);h1,p1=carrier(m2,q1.address,bank.layout)
        assert q0.pins!=q1.pins and p0['proof']!=p1['proof']and p0['raw_sha']==p1['raw_sha']and h1.fingerprint==h0.fingerprint
        stale=refused(lambda:audit_unbound(m2,q0,adapter,lease));stale_generation=refused(lambda:audit_unbound(m,q0,adapter,lease));same_obs=audit_unbound(m2,q1,adapter,lease);assert same_obs.geometry_equal and not same_obs.joined_authority
        proof_only_revision_refused=refused(lambda:qualify_revision(m2,q0,q1,bank.layout))
        # Actual source-only semantic revision (different relation geometry).
        new_state={k:tuple(v[i]for i in (1,2,0))for k,v in states[a].items()};rev_receipts=record(body,'obs-'+a,a,new_state,revision=2);m3=m2.refresh();q2=QualifiedPacket.issue(m3,q0.address);h2,p2=carrier(m3,q2.address,bank.layout);evidence=qualify_revision(m3,q1,q2,bank.layout)
        assert evidence.carrier==h2.fingerprint and evidence.groups==2 and evidence.role=='relation';assert np.array_equal(h1.fields[0],h2.fields[0])and np.array_equal(h1.fields[2],h2.fields[2])and not np.array_equal(h1.fields[1],h2.fields[1])
        revised_obs=audit_unbound(m3,q2,adapter,lease);assert not revised_obs.geometry_equal and not revised_obs.joined_authority
        prev_refused=refused(lambda:audit_unbound(m3,q1,adapter,lease));qb2=QualifiedPacket.issue(m3,qb0.address);hb2,pb2=carrier(m3,qb2.address,bank.layout)
        assert qb0.pins==qb2.pins and all(np.allclose(x,y,atol=1e-8,rtol=0)for x,y in zip(hb0.fields,hb2.fields))
        # External revocation: independent source authority refuses immediately;
        # physical native page and live coordinate remain unchanged (the gap).
        for receipt in rev_receipts:body.revoke(receipt)
        m4=m3.refresh();revoked_issue=refused(lambda:QualifiedPacket.issue(m4,q0.address));revoked_audit=refused(lambda:audit_unbound(m4,q2,adapter,lease));revoked_generation=refused(lambda:audit_unbound(m3,q2,adapter,lease))
        assert adapter.validate(lease).fingerprint==h0.fingerprint and bank.fingerprint()==before and bank.state()==state and page.revision==native_local_revision
        # Cold native archive has no external proof. New view has new authority,
        # old lease must fail there, fresh native lease still unbound to foreign.
        restored=NativeKnowledgeCore.from_state(state);rv=CoordinateView(owner,restored);ra=NKB2GeometryPort(owner,restored,rv);fresh=rv.compose(*(rv.address(page.key,r)for r in ROLES));native_foreign_refused=refused(lambda:audit_unbound(fm,fq,ra,lease));restored_obs=audit_unbound(fm,fq,ra,fresh);assert restored_obs.geometry_equal and not restored_obs.joined_authority and restored.fingerprint()==before
        return dict(source_seed=source_seed,native_seed=native_seed,status='unbound_confirmed',physical_ticks=row['ticks'],physical_source_observation=dict(note='transport only; tiny prompt not Y575 lexical source',updates=row['updates'],zero_dose_rows=len(doses),event=asdict(event),page=dict(key=page.key,revision=page.revision,event=page.event,sha=page.fingerprint,carrier=page.code.fingerprint),native_state_page_fields=page_fields),
            schema=schema(),initial=asdict(baseline),foreign=asdict(foreign_obs),same_value_revision=asdict(same_obs),different_relation_revision=asdict(revised_obs),restored_foreign=asdict(restored_obs),
            refusal=dict(foreign_external=foreign_refused,stale_external_packet=stale,stale_external_generation=stale_generation,proof_only_revision=proof_only_revision_refused,previous_external=prev_refused,revoked_issue=revoked_issue,revoked_audit=revoked_audit,revoked_generation=revoked_generation,foreign_native_lease=native_foreign_refused),
            relation_revision_evidence=asdict(evidence),relation_delta=float(np.linalg.norm(h1.fields[1]-h2.fields[1])),same_value_proof_change=True,foreign_same_geometry=True,stable_unrelated_pins=qb0.pins==qb2.pins,stable_carrier_exact=hb0.fingerprint==hb2.fingerprint,native_bank_unchanged=True,native_lease_still_valid_after_revoke=True,native_archive_keeps_no_external_proof=True)
    finally:owner.close()


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as d:
        root=n4._root(d);rows=[run_pair(a,b,root)for a,b in PAIRS]
    return dict(source=SOURCE,pairs=PAIRS,rows=rows,physical_ticks=sum(r['physical_ticks']for r in rows),joined_authority=False,execution_permitted=False)


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
