#!/usr/bin/env python3
"""Actual native CA3 component with existing source chart and pinned GPT-2 BPE.

The compiler is fit only on its existing authored observations. First of six
positive surfaces is a source enrollment, the other five are read only.
All role labels and UKC cue grants come from the independent fixture, not an
output or hidden answer supplied to the bank.
"""
import argparse,json,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch

from compiler import grounding,dataset,Compiler,I,C,observed
from bpe_input import BPECodec,BPEInputAuthority
from knowledge_core import KnowledgeCore, Evidence,Cue
from address import Request,Span,AddressAuthority
from bank import ContextBank,FIELDS
from apical_readback import ReadbackLease
from test_context import owner
from writer import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.tokenizer import _init_bpe_worker
from dataclasses import asdict,replace

ROLES=("giver","receiver","context")

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def source_core(seed):
    k=KnowledgeCore(ROLES);rng=np.random.default_rng(seed)
    for n in tuple(I)+tuple(C):k.add_anchor(n,rng.normal(size=64))
    return k

def install_fact(k,scene):
    occurrence="scene:"+":".join(scene)
    key=("world",occurrence,"w0")
    if key in k.witnesses.latest:return
    for i in (0,1):
        k.observe(Evidence("world",f"{occurrence}:{i}",occurrence,f"w{i}",f"source-{i}",-1,"append",
                           tuple(zip(ROLES,scene))))

def fixture_request(k,o,labels,*,register=True):
    # Explicit fixture source role observations, distinct from compiler output.
    # Label mapping comes from the declared test inventory, never retrieved
    # from a response. Both scene participants and context occur in the input.
    expected={"giver":labels["roles"]["giver"],"receiver":labels["roles"]["receiver"],"context":labels["context"]}
    qid=hashlib.sha256(o.raw).hexdigest();spans=[]
    for role in ROLES:
        s=next(s for s in o.slots if s.role==("fact_context" if role=="context" else role))
        ident=expected[role];w=tuple((f"cue:{qid}:{role}:{i}",f"input-{i}")for i in (0,1))
        if register:
            for event,g in w:k.observe_cue("world",qid,role,ident,event,g)
        spans.append(Span(Cue(role,ident,w,qid),s.start,s.end))
    return Request("world",o.raw,labels["requested_role"],tuple(spans))

def panel(codec,seed):
    ground=grounding();train,cases=dataset();bind=BPEInputAuthority(codec,ground,train)
    k=source_core(seed);authority=AddressAuthority(k,input_binding=bind);literal=AddressAuthority(k);o=owner(seed);bank=ContextBank(o,authority,capacity=32)
    raw_owner=data_sha256(o.export_state_dict())
    baseline=Compiler(ground,train)
    groups=defaultdict(list);neg=[]
    for name,obj,label in cases:
        out=baseline.compile(obj.raw)
        if label["status"]=="candidate":
            require(out["status"]=="candidate","compiler input panel mismatch")
            scene=(label["roles"]["giver"],label["roles"]["receiver"],label["context"])
            install_fact(k,scene)
            groups[scene+(label["requested_role"],)].append((name,obj,label))
        else:
            neg.append((name,obj,label,out["status"]))
    require(len(groups)==16 and all(len(v)==6 for v in groups.values()),"unexpected fixed panel")
    rng=np.random.default_rng(seed);v=rng.normal(size=64);q=(v/np.linalg.norm(v)).astype(np.float32)
    records=[];first=[];requests={}
    for key,items in groups.items():
        name,obj,label=items[0];req=fixture_request(k,obj,label)
        qualified=authority.qualify(req)
        require(qualified.status=="observed" and literal.qualify(req).status!="observed","opaque alias boundary")
        b=bind.bind(req)
        require(b.status=="bound" and list(b.ids)==ZiwagoPureSynapticDialogueOrganismV14.encode_text(None,obj.raw.decode()),"Flat BPE ids mismatch")
        stage=bank.prepare(o,req,q);require(stage is not None and stage.status=="APPEND","native enrolled source")
        bank.commit(o,stage);first.append((key,req,stage.row,items));requests[req.query_id]=req
        # Verify exact original native writer using source BPE (no responses).
        rec=bank.read(o,req,q);require(rec.row==stage.row,"enrollment read")
        records.append(dict(kind="enroll",key=key,case=obj.sid,raw_sha=req.query_id,raw=obj.raw.decode(),row=stage.row,selected=rec.row,address=qualified.address.digest,
             token_ids=b.ids,spans=[asdict(s)for s in b.spans],input_proof=b.proof,source_proof=qualified.proof,exact_flat_ids=True,
             stage_before=stage.prior_digest,stage_after=stage.result_digest))
    for key,req,expected,items in first:
        for name,obj,label in items[1:]:
            r=fixture_request(k,obj,label);requests[r.query_id]=r;b=bind.bind(r);qual=authority.qualify(r)
            require(b.status=="bound" and list(b.ids)==ZiwagoPureSynapticDialogueOrganismV14.encode_text(None,obj.raw.decode()),"Flat BPE ids mismatch")
            require(qual.status=="observed" and qual.address==authority.qualify(req).address and qual==authority.qualify(r,use_index=False),"address transfer")
            select=bank.read(o,r,q);require(select.row==expected and select.eligible==(expected,),"scoped BPE read")
            records.append(dict(kind="held_surface",key=key,case=obj.sid,raw_sha=r.query_id,family=name,raw=obj.raw.decode(),row=expected,selected=select.row,address=qual.address.digest,
                 token_ids=b.ids,spans=[asdict(s)for s in b.spans],input_proof=b.proof,source_proof=qual.proof,exact_flat_ids=True))
    # A *separate disposable actual readout component* is explicitly populated
    # with exact scoped bank bytes. Marker traces are test-only, distinct per
    # row: no text-generation or learning claim. Compare actual q-only trace
    # resolve against current qualified global row handoff.
    receiver=owner(seed+100);_,captured,entries=bank.snapshot(o)
    for f in FIELDS:setattr(receiver,f,getattr(captured,f).clone())
    for i in range(len(entries)):receiver.register_episode_trace(i,[1200+i,1300+i])
    receiver_pin=data_sha256(receiver.export_state_dict())
    lease=ReadbackLease(bank,o,receiver)
    for record in records:
        legacy_row,_=receiver.resolve_episode_pole(torch.from_numpy(q.copy()))
        apical=lease.read(requests[record["raw_sha"]],q)
        require(apical.status=="unique" and apical.row==record["row"]
                and apical.trace==(1200+record["row"],1300+record["row"]),"explicit-row native trace readback")
        record.update(apical=dict(row=apical.row,trace=apical.trace,resonance=apical.resonance,
                      legacy_q_row=legacy_row,legacy_q_trace=tuple(receiver.episode_trace(legacy_row)),
                      marker_only=True,execution_permitted=False))
    # No held source fitting: only first 16 wrote. Verify all 50 negatives at
    # chart boundary and through the actual AddressAuthority with forged
    # optimistic source metadata drawn from declared fixture where possible.
    negative=[]
    for name,obj,label,expected in neg:
        # A forced optimistic proposal reuses visible typed roles where known;
        # unknown/invalid candidates still fail *before* any native access.
        fake_label=label if "roles"in label else {"roles":{"giver":"h0","receiver":"h1"},"context":"k0","requested_role":"giver"}
        r=fixture_request(k,obj,fake_label)
        qual=authority.qualify(r);s=bank.read(o,r,q)
        require(qual.status!="observed" and s.row is None,"negative source erroneously admitted")
        negative.append(dict(case=obj.sid,raw_sha=r.query_id,raw=obj.raw.decode(),family=name,chart=expected,status=qual.status,selected=s.row))
    # Explicitly revoke a cue in the first enrolled input; matching chart
    # surfaces remain independently grounded, yet original pole authority
    # must not silently be repinned. Other address rows stay available.
    k0,r0,row0,items=first[0];pending=bank.prepare(o,r0,q);before=bank.snapshot(o)[1].digest()
    bind.revoke_cue(r0.scope,r0.query_id,r0.spans[0].cue.witnesses[0][0])
    try:bank.commit(o,pending)
    except ValueError:stale_refused=True
    else:raise RuntimeError("stale cue stage admitted")
    t=fixture_request(k,items[1][1],items[1][2])
    require(authority.qualify(t).status=="observed","other input provenance unavailable")
    require(bank.read(o,r0,q).row is None and bank.read(o,t,q).status=="no_current_pole","revoked original source repinned")
    require(not lease.read(r0,q).trace and not lease.read(t,q).trace,"revoked native trace fallback")
    require(data_sha256(receiver.export_state_dict())==receiver_pin,"readback receiver changed")
    unaffected=[bank.read(o,r,q).row for _,r,_,_ in first[1:]]
    require(unaffected==list(range(1,16)) and before==bank.snapshot(o)[1].digest(),"unaffected bank or revocation")
    require(raw_owner==data_sha256(o.export_state_dict()),"actual component owner changed")
    return dict(seed=seed,records=records,negative=negative,write_rows=bank.snapshot(o)[0],stale_stage_refused=stale_refused,
                revoked_source_and_new_wrapper_refused=True,unaffected_after_revoke=len(unaffected),
                bank_digest=before,owner_exact=True,readback_receiver_exact=True,release_permitted=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);codec=BPECodec(a.assets)
    _init_bpe_worker(str(a.assets/"vocab.json"),str(a.assets/"merges.txt"))
    results=[panel(codec,seed)for seed in (7201,7207,7211)]
    body=json.dumps(dict(status="complete",panels=results),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    a.out.write_text(body);print("SHA256",hashlib.sha256(body.encode()).hexdigest())
