"""Synthetic exact joint-control receipts; actual native audit separate."""
from fractions import Fraction
import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y475.joint_dose import joint_slot,verify_base,mass
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
if __package__:
 from .joint import prepare_joint,packed
else:
 from joint import prepare_joint,packed

def test_exact_joint_planned_support_and_changed_x_refusal():
 x=np.array([[.25,.5]],dtype=np.float32);q=np.array([.125,.25],dtype=np.float32);s=q[::-1].copy();outputs,meta=joint_slot((x,x),(q,s));assert meta['status']=='exact' and mass(outputs[0])==mass(outputs[1]);assert verify_base(x,outputs[0],meta,0)
 changed=x.copy();changed[0,0]=np.nextafter(changed[0,0],np.float32(np.inf))
 with pytest.raises(ValueError):verify_base(changed,outputs[0],meta,0)
 wrong=outputs[0].copy();wrong[0]=np.nextafter(wrong[0],np.float32(np.inf))
 with pytest.raises(ValueError):verify_base(x,wrong,meta,0)

def test_joint_full_plan_valid_replicates_and_same_mass():
 cs=tuple(BranchCodec(tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)),tuple(range(7)),(.4,.8,.2,.9,.3,.5,.6),128,7,str(z+1)*64) for z in range(2));op=np.zeros((24,2,7),bool);op[[3,8,12]]=True;mp=plan(cs,op,support_version='synthetic-joint',method='facet',min_active_facets=4)
 w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));h=q.packet.payload
 anchor=dict(rows=[[dict(raw_input=packed(np.zeros((1,128),np.float32))) for _ in range(24)] for z in range(2)]);p=prepare_joint(mp,q,m,anchor);assert p['feasible'] and q.packet.payload==h
 for z in range(2):
  for i in range(24):
   a,b,c,s=[p['outputs'][k][z][i] for k in ('carrier_lexical','event','neutral','sham')];assert np.array_equal(a,b) and np.array_equal(a,c) and mass(a)==mass(s)

def test_frozen_complete_physical_and_fit_summary():
 import json
 from pathlib import Path
 p=Path(__file__).parent;a=json.loads((p/'actual.json').read_text());f=json.loads((p/'fit_actual.json').read_text());r=[v for x in a for v in x['records']];assert sum(x['physical_ticks'] for x in a)==2200 and f['physical_ticks']==508 and f['selected_order'] is None
 assert len(r)==12 and all(v['physical_pair_qualified'] and v['joint_case'] for v in r) and sum(v['old_case'] for v in r)==8
 assert sum(v['planned_slots'] for v in r)==58 and sum(v['joint_slots'] for v in r)==58 and sum(v['old_slots'] for v in r)==54
