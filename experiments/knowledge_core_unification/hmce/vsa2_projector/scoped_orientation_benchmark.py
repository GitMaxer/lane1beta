"""Actual Flat input-only scoped orientation bank A->B retention experiment.

Context IDs are explicitly supplied by the authored source schema. No
automatic semantic-context discovery or factual authority claimed. Forced
wrong context stress demonstrates why dispatch must be qualified externally.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from . import role_orientation as ro
from .role_orientation_curriculum import TRANSFER,transfer_clause,label
from .role_orientation_interface import fit_pair,pair_fit_rows,ClauseEvidence
from .scoped_orientation_bank import OrientationBank,ContextReceipt

SEEDS=(8941,8951,8963)
BY="observed-ordinary-agent-patient/v1"
TRANSFER_SCOPE="observed-transfer-agent-recipient/v1"

def observations(core,text):
    ids=core.encode_text(text)
    v=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
    ix=[i for i,t in enumerate(ids) if core.decode_token(t).strip().isalpha()
        and core.decode_token(t).strip()[:1].isupper()]
    return v,tuple((i,i+1) for i in ix),sha256(text.encode()).hexdigest()


def transfer_fit_rows(core,groups):
    rows=[]
    for i,(group,ns) in enumerate(groups):
        tr=TRANSFER["fit"][i%len(TRANSFER["fit"])]
        for pat in ro.KNOWN:
            x=[ns[k] for k in pat]
            for a in (False,True):
                for b in (False,True):
                    text=transfer_clause(*x[:2],*tr[:3],a)+"; "+transfer_clause(*x[2:],*tr[3:],b)+"."
                    v,spans,h=observations(core,text)
                    mask=np.zeros(len(v),bool)
                    for i0,_ in spans:mask[i0]=True
                    view=ro.feature(v,mask,"last")
                    rows.append((str(group),label(ns,pat,a,b),{"last":view},h))
    return rows


def by_clause(ns,voice,phase,i):
    a,b=ns
    if phase=="anchor":return f"{a} {'was helped by' if voice else 'had already helped'} {b} yesterday."
    if phase=="cal":
        verb=("contacted","observed")[i%2]
        return f"{a} {'had been '+verb+' by' if voice else 'had very recently '+verb} {b} near the station."
    verb=("approached","encountered","visited")[i%3]
    if i%2==0:return f"{a} {'was '+verb+' by' if voice else 'has now '+verb} {b} outside the building."
    return f"{a} {'will be '+verb+' by' if voice else 'will soon have '+verb} {b} after dusk."


def transfer_text(ns,voice,phase,i):
    a,b=ns
    if phase=="anchor":phr=("gave a book to","accepted a book from")
    elif phase=="cal":phr=(("gave a card to","obtained a card from"),("forwarded a record to","received a record from"))[i%2]
    else:phr=(("placed a call to","received a call from"),("sent an invitation to","received an invitation from"),
              ("passed a request to","got a request from"))[i%3]
    return f"{a} {phr[int(voice)]} {b} later."


def wrong_text(ns,scope,i):
    a,b=ns
    if scope==BY:phrase=("stood by","waited by")[i%2]
    else:phrase=("kept the news from","hid a letter from")[i%2]
    return f"{a} {phrase} {b} yesterday."


def make_evidence(core,groups,scope,phase):
    fn=by_clause if scope==BY else transfer_text
    out=[];guard=[]
    for i,(g,ns) in enumerate(groups):
        for voice in (False,True):
            v,spans,h=observations(core,fn(ns,voice,phase,i))
            if len(spans)!=2:raise RuntimeError("single-clause mention count")
            row=ClauseEvidence.from_tokens(g,h,v,spans,int(voice))
            out.append(row);guard.append(row)
        if phase=="cal":
            a,b=ns
            # Explicitly unsupported mention inventory, not semantic unknown
            # inference from geometry. Same-marker unknown-domain guard separate.
            v,spans,h=observations(core,f"{a} and {b} and {a} were mentioned.")
            if len(spans)!=3:raise RuntimeError("unknown mention fixture")
            out.append(ClauseEvidence.from_tokens(g,h,v,spans,None))
            v,spans,h=observations(core,wrong_text(ns,scope,i))
            guard.append(ClauseEvidence.from_tokens(g,h,v,spans,None))
    return out,guard


def describe(rows,bank):
    # Positive held cells (scope, tokens, spans, source SHA, actor-slot label).
    out=[]
    for scope,v,spans,h,agent in rows:
        rec=ContextReceipt.from_observation(scope,h,v,spans)
        out.append(bank.predict(rec,v,spans))
    metrics={"known":len(rows),"correct":0,"wrong":0,"refused":0}
    for r,q in zip(rows,out):
        if q["status"]!="candidate":metrics["refused"]+=1
        elif q["agent_index"]==r[-1]:metrics["correct"]+=1
        else:metrics["wrong"]+=1
    return metrics,out


def experiment(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    if len(pool)<304:raise RuntimeError("name inventory")
    names=np.random.default_rng(seed+71023).permutation(pool)[:304]
    ids=[core.encode_text(n)[0] for n in names]
    if len(set(ids))!=304:raise RuntimeError("source name alias")
    cursor=0;inventory={}
    def alloc(tag,n,k):
        nonlocal cursor
        x=names[cursor:cursor+n*k].reshape(n,k)
        inventory[tag]=sha256(np.asarray(ids[cursor:cursor+n*k],dtype="<u4").tobytes()).hexdigest()
        cursor+=n*k
        return [(f"{tag}:{j}",tuple(row)) for j,row in enumerate(x)]
    fit_a,fit_b=alloc("by-fit",16,4),alloc("transfer-fit",16,4)
    an_a,an_b=alloc("by-anchor",4,2),alloc("transfer-anchor",4,2)
    ca_a,ca_b=alloc("by-cal",16,2),alloc("transfer-cal",16,2)
    he_a,he_b=alloc("by-held",24,2),alloc("transfer-held",24,2)
    assert cursor==304
    pair_a=fit_pair(pair_fit_rows(core,fit_a,mixed=False))
    pair_b=fit_pair(transfer_fit_rows(core,fit_b))
    anchor_a,_=make_evidence(core,an_a,BY,"anchor")
    anchor_b,_=make_evidence(core,an_b,TRANSFER_SCOPE,"anchor")
    cal_a,guard_a=make_evidence(core,ca_a,BY,"cal")
    cal_b,guard_b=make_evidence(core,ca_b,TRANSFER_SCOPE,"cal")
    bank0=OrientationBank()
    try:bank_a=bank0.with_context(BY,pair_a,anchor_a,cal_a,expected_digest=bank0.digest());a_status="qualified"
    except ValueError as e:bank_a=bank0;a_status=str(e)
    before=bank_a.snapshot()
    try:bank_ab=bank_a.with_context(TRANSFER_SCOPE,pair_b,anchor_b,cal_b,expected_digest=bank_a.digest());b_status="qualified"
    except ValueError as e:bank_ab=bank_a;b_status=str(e)
    if before!=bank_a.snapshot():raise RuntimeError("old bank changed")
    admitted={e.context:e.model for e in bank_ab.entries}
    def held(scope,rs):
        fn=by_clause if scope==BY else transfer_text
        out=[]
        for i,(g,ns) in enumerate(rs):
            for voice in (False,True):
                v,spans,h=observations(core,fn(ns,voice,"held",i))
                if len(spans)!=2:raise RuntimeError("held mention count")
                out.append((scope,v,spans,h,int(voice)))
        return out
    a=held(BY,he_a);b=held(TRANSFER_SCOPE,he_b)
    a0,q0=describe(a,bank_a);a1,q1=describe(a,bank_ab)
    b0,_=describe(b,bank_a);b1,qb=describe(b,bank_ab)
    retention=sum(x==y for x,y in zip(q0,q1))
    if retention!=len(a):raise RuntimeError("cross-context retention changed")
    restored=OrientationBank.restore(bank_ab.snapshot(),expected_digest=bank_ab.digest())
    _,qa2=describe(a,restored);_,qb2=describe(b,restored)
    if qa2!=q1 or qb2!=qb:raise RuntimeError("bank round-trip changed")
    # Same numeric input, explicit but wrong context tag. This is not a
    # supported source assertion; intentionally demonstrate potential error.
    cross_a,_=describe([(TRANSFER_SCOPE,*r[1:]) for r in a],bank_ab)
    cross_b,_=describe([(BY,*r[1:]) for r in b],bank_ab)
    wrong=[];unregistered=[]
    for scope,rs in ((BY,he_a),(TRANSFER_SCOPE,he_b)):
        for i,(g,ns) in enumerate(rs):
            v,spans,h=observations(core,wrong_text(ns,scope,i))
            wrong.append((scope,v,spans,h,0))
            unregistered.append(("unsupported-domain/v1",v,spans,h,0))
    forced,_=describe(wrong,bank_ab);qualified,q_unknown=describe(unregistered,bank_ab)
    if any(q["status"]=="candidate" for q in q_unknown):raise RuntimeError("unknown context admitted")
    scope_guard={}
    for scope,p,an,ca in ((BY,pair_a,anchor_a,guard_a),(TRANSFER_SCOPE,pair_b,anchor_b,guard_b)):
        try:bank0.with_context(scope,p,an,ca,expected_digest=bank0.digest());scope_guard[scope]="qualified"
        except ValueError as e:scope_guard[scope]=str(e)
    # A receipt pins exact view+spans; this is not semantic authentication.
    scope,v,spans,h,_=a[0];receipt=ContextReceipt.from_observation(scope,h,v,spans)
    altered=v.copy();altered[0,0]+=.001
    tampered=bank_ab.predict(receipt,altered,spans)
    if tampered["status"]!="unknown":raise RuntimeError("tampered cue accepted")
    return dict(names=304,name_token_overlap=0,name_splits=inventory,by_status=a_status,transfer_status=b_status,
                old_by=a0,after_by=a1,before_transfer=b0,after_transfer=b1,retention_exact=retention,
                unknown_context=qualified,forced_wrong_context=cross_a,forced_wrong_context_transfer=cross_b,
                forced_same_marker_wrong_domain=forced,domain_guard=scope_guard,
                bank_a_pin=bank_a.digest(),bank_ab_pin=bank_ab.digest(),
                model_pins={k:v.digest() for k,v in admitted.items()},
                calibration_coverage={k:v.calibration_coverage for k,v in admitted.items()},
                snapshot_bytes=len(bank_ab.snapshot().encode()))


def run(root,seeds):
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    torch.set_num_threads(1)
    for f,h in ro.ASSETS.items():
        if sha256((root/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    out={}
    for seed in seeds:
        core=Flat(root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            def enc_hash():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                             for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            before=clock();pins=enc_hash();updates=core.vsa_encoder.hashed_sdr.learn_updates
            r=experiment(core,seed);after=clock()
            if before!=after or pins!=enc_hash() or updates!=core.vsa_encoder.hashed_sdr.learn_updates:
                raise RuntimeError("physical/encoder state changed")
        finally:core.close()
        out[str(seed)]={**r,"clocks_before":before,"clocks_after":after,"encoder_pins":pins}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    result={"scope":"actual_native_flat_BPE_input_only_source_provided_context_bank","assets":ro.ASSETS,"seeds":run(a.assets,a.seeds)}
    raw=json.dumps(result,indent=2,allow_nan=False)
    if a.out is None:print(raw)
    else:a.out.write_text(raw+"\n")
