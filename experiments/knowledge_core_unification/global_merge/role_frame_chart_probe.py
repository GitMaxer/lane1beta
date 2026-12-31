"""Fresh actual BPE scope-concordance gate before semantic role-block relay."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..hmce.vsa2_projector import role_orientation as ro
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge,ScopeCheck
from ..hmce.vsa2_projector.scope_contrast import ContrastPair,span
from ..hmce.vsa2_projector.scope_contrast_probe import PAIRS,POLY
from ..hmce.vsa2_projector.scope_microfield_probe import BY,TR,T
from ..hmce.vsa2_projector.scoped_orientation_benchmark import (
    BY as BANK_BY,TRANSFER_SCOPE as BANK_TR,observations,transfer_fit_rows,make_evidence)
from ..hmce.vsa2_projector.role_orientation_interface import fit_pair,pair_fit_rows
from ..hmce.vsa2_projector.scoped_orientation_bank import OrientationBank,ContextReceipt
from ..hmce.vsa2_residual.scoped_role_bridge import route_scoped
from .scope_role_gate import ScopeRoleGate
from .role_frame_chart import RoleObservation,fit_role_chart,route_frame_role
from .role_frame_owner import RoleFrameOwner
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots

def experiment(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    pool=np.random.default_rng(seed+74823).permutation(pool)
    i=0;h=sha256();splits={}
    def alloc(tag,n,k):
        nonlocal i
        if i+n*k>len(pool):raise RuntimeError("disjoint single-token name budget")
        x=pool[i:i+n*k].reshape(n,k)
        ids=[core.encode_text(n)[0] for n in x.ravel()]
        if len(set(ids))!=len(ids):raise RuntimeError("name alias")
        i+=n*k;splits[tag]=sha256(np.asarray(ids,dtype="<u4").tobytes()).hexdigest()
        return [(f"{tag}-{j}",tuple(row)) for j,row in enumerate(x)]
    fit_a,fit_b=alloc("bank-a-fit",8,4),alloc("bank-b-fit",8,4)
    an_a,an_b=alloc("bank-a-anchor",4,2),alloc("bank-b-anchor",4,2)
    ca_a,ca_b=alloc("bank-a-cal",8,2),alloc("bank-b-cal",8,2)
    pair_a=fit_pair(pair_fit_rows(core,fit_a,mixed=False));pair_b=fit_pair(transfer_fit_rows(core,fit_b))
    aa,_=make_evidence(core,an_a,BANK_BY,"anchor");ab,_=make_evidence(core,an_b,BANK_TR,"anchor")
    ac,_=make_evidence(core,ca_a,BANK_BY,"cal");bc,_=make_evidence(core,ca_b,BANK_TR,"cal")
    bank=OrientationBank();statuses={}
    for context,pair,an,ca in ((BANK_BY,pair_a,aa,ac),(BANK_TR,pair_b,ab,bc)):
        try:bank=bank.with_context(context,pair,an,ca,expected_digest=bank.digest());statuses[context]="qualified"
        except ValueError as e:statuses[context]=str(e)
    def obs(textnames,phrase):
        a,b=textnames;text=f"{a} {phrase} {b} yesterday."
        v,k,p=observations(core,text)
        if len(k)!=2:raise RuntimeError("mention boundary")
        h.update(bytes.fromhex(p));h.update(v.astype("<f4").tobytes())
        return v,k,p
    def scopefit(scope,tag):
        pairs=[];namepairs=alloc(tag,24,2);j=0
        for p,n in PAIRS[scope]:
            for rep in range(2):
                g,ns=namepairs[j];j+=1;x,k,a=obs(ns,p)
                _,ns=namepairs[j];j+=1;y,l,b=obs(ns,n)
                pairs.append(ContrastPair(g,scope,a,b,span(x,k),span(y,l)))
        return pairs
    def checks(scope,tag,known,unknown):
        names=alloc(tag,len(known)+len(unknown),2);j=0;out=[]
        for expected,rows in ((scope,known),(None,unknown)):
            for phrase in rows:
                g,ns=names[j];j+=1;x,k,p=obs(ns,phrase)
                out.append(ScopeCheck(g,p,expected,span(x,k)))
        return out
    sa,sb=scopefit(BY,"scope-a"),scopefit(TR,"scope-b")
    ca=checks(BY,"scope-a-cal",T["held"][BY][:3],["was standing by","was waiting by"])
    cb=checks(TR,"scope-b-cal",T["held"][TR][:3],["kept a book from","hid a note from"])
    k=ScopeKnowledge();k,_=k.extend(sa,ca,expected_digest=k.digest());k,_=k.extend(sb,cb,expected_digest=k.digest())
    mapping=tuple(sorted((s,b) for s,b in ((BY,BANK_BY),(TR,BANK_TR)) if statuses[b]=="qualified"))
    gate=ScopeRoleGate(k,bank,mapping) if mapping else None
    data=[]
    for scope,context,truths in ((BY,BANK_BY,(1,1,1,0,0,0)),(TR,BANK_TR,(0,1,0,1,0,1))):
        names=alloc("known-"+scope,6,2)
        for (_,ns),phrase,truth in zip(names,T["held"][scope],truths):
            v,spans,p=obs(ns,phrase);data.append((scope,context,v,spans,p,truth))
    neg=[]
    for scope,context,phrases in ((BY,BANK_BY,["was standing by","had seen a sign near","had called for"]),
                                  (TR,BANK_TR,["kept a book from","gave up on","received no reply from"])):
        for (_,ns),phrase in zip(alloc("stress-"+scope,len(phrases),2),phrases):
            v,spans,p=obs(ns,phrase);neg.append((None,context,v,spans,p,None))
    fit_roles=[];cal_roles=[]
    for scope,truths in ((BY,(1,1,1,0,0,0)),(TR,(0,1,0,1,0,1))):
        for phase,reps,target in (("role-fit",2,fit_roles),("role-cal",1,cal_roles)):
            names=iter(alloc(phase+"-"+scope,6*reps,2))
            for phrase,truth in zip(T["held"][scope],truths):
                for _ in range(reps):
                    g,ns=next(names);v,spans,p=obs(ns,phrase)
                    target.append(RoleObservation(g,p,scope,truth,span(v,spans)))
    owner=RoleFrameOwner(k,tuple(fit_roles),tuple(cal_roles))
    restored=RoleFrameOwner.restore(owner.snapshot(),expected_digest=owner.digest())
    chart=restored.chart
    assert chart.digest()==owner.chart.digest()
    def run(rows,flip=False):
        stats={m:dict(correct=0,wrong=0,refused=0,unknown_accepted=0,unknown_refused=0) for m in ("direct","gate","typed_frame","consensus")}
        for s,c,v,spans,p,y in rows:
            if flip:c=BANK_TR if c==BANK_BY else BANK_BY
            rec=ContextReceipt.from_observation(c,p,v,spans)
            models=[e.model.digest() for e in bank.entries if e.context==c]
            model=models[0] if models else None
            raw=route_scoped(bank,rec,v,spans,expected_bank_pin=bank.digest(),expected_context=c,
                             expected_source_sha=p,expected_model_pin=model)
            r=gate.read(v,spans,rec,expected_gate_pin=gate.digest(),expected_source_sha=p,expected_model_pin=model) if gate else None
            q=route_frame_role(chart,v,spans,rec,expected_chart_pin=chart.digest(),
                               expected_source_sha=p,context_map=((BY,BANK_BY),(TR,BANK_TR)))
            local=q.actor if q.status=="candidate" else None
            if local is not None and not flip and s is not None and local==y:
                np.testing.assert_array_equal(q.vector,arrange_slots(v,spans,y))
            assert not q.execution_permitted and q.witnessed is None
            bank_actor=raw.agent if raw.status=="candidate" else None
            ga=r.orientation.agent if r is not None and r.status=="candidate" else None
            scores=(bank_actor,ga,local,local if ga==local else None)
            for m,actor in zip(stats,scores):
                candidate=actor is not None
                if s is None or flip:stats[m]["unknown_accepted" if candidate else "unknown_refused"]+=1
                else:stats[m]["refused" if not candidate else "correct" if actor==y else "wrong"]+=1
        return stats
    return dict(name_count=i,source_splits=splits,input_sha=h.hexdigest(),bank_status=statuses,bank_pin=bank.digest(),
                scope_knowledge_pin=k.digest(),gate_pin=None if gate is None else gate.digest(),role_chart_pin=chart.digest(),role_owner_pin=owner.digest(),role_owner_bytes=len(owner.snapshot().encode()),qualified_role_frames=len(chart.qualified),
                held=run(data),forced_wrong_scope=run(data,True),hard_unknown=run(neg))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out={}
    for f,h in ro.ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    for seed in (10037,10039,10061):
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def pins():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
            before,pin=clocks(),pins()
            r=experiment(core,seed);assert before==clocks() and pin==pins()
            out[str(seed)]={**r,"clocks":before,"encoder_pins":pin};print(seed,r["held"],r["forced_wrong_scope"],r["hard_unknown"],flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="actual_BPE_typed_frame_orientation_vs_latent_bank",assets=ro.ASSETS,seeds=out),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
