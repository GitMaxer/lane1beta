"""Audit actual frozen weighted certificates and selected physical transport."""
import argparse,json,math,base64
from pathlib import Path
import torch
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def tensor_receipt(r):
    dtype={"torch.float32":torch.float32,"torch.int64":torch.int64,"torch.int32":torch.int32}[r["dtype"]]
    return torch.frombuffer(bytearray(base64.b64decode(r["data"],validate=True)),dtype=dtype).reshape(r["shape"])

def independent_channel(ch,x,q,c):
    src=ch["source"];B0=tensor_receipt(src["base"]);idx=tensor_receipt(src["targets"]);elig=tensor_receipt(src["eligibility"])
    lr=c["learning_rate"];mod=c["task_modulation"];denom=c["denominator"];scale=c["scale"];samples=c["chemical_samples"]
    assert len(samples)==len(x)==len(elig)
    ds=torch.zeros_like(B0);qs=torch.zeros_like(B0);coeff=[];mag=torch.zeros_like(B0,dtype=torch.float64)
    for t in range(len(x)):
        da=max(.25,min(2.,.5+samples[t]["da_phasic"]))
        k=lr*mod*da*(samples[t]["nmda_gain"] if ch["name"]=="recurrent" else 1.)
        a=elig[t].double()*(k/denom);coeff.append(a)
        ds.add_(k*elig[t]*x[t][idx],alpha=1./denom);qs.add_(k*elig[t]*q[t][idx],alpha=1./denom)
        mag.add_(a.abs()*(x[t][idx].double().abs()+q[t][idx].double().abs()))
    # Verify both direct summation and exact algebraic residual telescoping.
    A=torch.stack(coeff);r=(x.double()-q.double()).cumsum(0);assert float(r.abs().max())<=scale*.5+1e-12
    exact=(A*(x.double()-q.double())[:,idx]).sum(0)
    telescope=A[-1]*r[-1][idx]
    if len(A)>1:telescope+=((A[:-1]-A[1:])*r[:-1][:,idx]).sum(0)
    assert torch.allclose(exact,telescope,rtol=0.,atol=1e-12)
    tv=(A[1:]-A[:-1]).abs().sum(0) if len(A)>1 else torch.zeros_like(A[0])
    unit=2.**-24;steps=len(A)+12;gamma=steps*unit/(1-steps*unit);active=B0>0
    worst=(.5*scale*(A[-1].abs()+tv)+gamma*mag+torch.finfo(torch.float32).tiny*steps)*active
    bound=worst
    if c["policy"]=="residual_guard":
        triangle=(A[-1]*r[-1][idx]).abs()
        if len(A)>1:triangle+=((A[:-1]-A[1:])*r[:-1][:,idx]).abs().sum(0)
        dsteps=8*len(A)+24;du=2.**-53;dgamma=dsteps*du/(1-dsteps*du)
        tight=(telescope.abs()+gamma*mag+torch.finfo(torch.float32).tiny*steps+dgamma*(triangle+mag)+torch.finfo(torch.float64).tiny*dsteps)*active
        bound=torch.minimum(worst,tight)
        assert math.isclose(float(bound.max()),ch["signed_raw_bound_max"],abs_tol=1e-12)
        assert math.isclose(float(worst.max()),ch["worst_raw_bound_max"],abs_tol=1e-12)
    ds*=active;qs*=active
    assert bool(((ds.double()-qs.double()).abs()<=bound+1e-12).all())
    qpre=(B0+qs).double()
    b=(bound+unit*(2*B0.double().abs()+2*qs.double().abs()+bound)+torch.finfo(torch.float32).tiny)*active
    veto=((qpre<=0)&active).any(-1,keepdim=True);stable=torch.where(veto,((qpre+b<=0)&active).any(-1,keepdim=True),((qpre-b>0)|~active).all(-1,keepdim=True))
    empty=~active.any(-1,keepdim=True);mass=qpre.clamp(0,1).sum(-1,keepdim=True);l1=b.sum(-1,keepdim=True)
    rounding=(B0.shape[-1]+8)*unit/(1-(B0.shape[-1]+8)*unit);low=mass-l1-rounding*(mass+l1)
    estimate=torch.where(veto|empty,torch.zeros_like(low),2*l1/low.clamp_min(1e-30)+8*rounding)
    safe=stable&(((low>1e-8)&(estimate<=c["cap"]))|veto|empty)
    def apply(delta):
        p=(B0+delta).clamp(0,1);v=((B0>0)&(p<=0)).any(-1,keepdim=True);p=torch.where(v,B0,p)
        mass=p.sum(-1,keepdim=True);return torch.where(mass>1e-8,p/mass.clamp_min(1e-8),p),v
    dense,dv=apply(ds);quant,qv=apply(qs);drift=(dense.double()-quant.double()).abs().sum(-1,keepdim=True)
    assert int(stable.sum())==ch["stable_rows"] and int(safe.sum())==ch["certified_rows"] and stable.numel()==ch["total_rows"]
    if c["policy"]=="residual_guard":
        # Raw receipt intentionally excludes dense shadow; reconstruct it here.
        oldb=(worst+unit*(2*B0.double().abs()+2*qs.double().abs()+worst)+torch.finfo(torch.float32).tiny)*active
        oldstable=torch.where(veto,((qpre+oldb<=0)&active).any(-1,keepdim=True),((qpre-oldb>0)|~active).all(-1,keepdim=True))
        oldl1=oldb.sum(-1,keepdim=True);oldlow=mass-oldl1-rounding*(mass+oldl1)
        oldestimate=torch.where(veto|empty,torch.zeros_like(oldlow),2*oldl1/oldlow.clamp_min(1e-30)+8*rounding)
        oldsafe=oldstable&(((oldlow>1e-8)&(oldestimate<=c["cap"]))|veto|empty)
        assert int(oldsafe.sum())==ch["worst_certified_rows"] and bool(oldsafe.all())==ch["worst_admitted"]
        assert not bool((oldsafe&~safe).any())
        ch.update(actual_branch_changes=int((dv!=qv).sum()),actual_max_row_l1=float(drift.max()),raw_error_max=float((ds.double()-qs.double()).abs().max()),raw_bound_max=float(bound.max()))
    assert bool(safe.all())==ch["admitted"] and int((dv!=qv).sum())==ch["actual_branch_changes"]
    assert math.isclose(float(drift.max()),ch["actual_max_row_l1"],abs_tol=1e-12,rel_tol=0.)
    assert math.isclose(float((ds.double()-qs.double()).abs().max()),ch["raw_error_max"],abs_tol=1e-12,rel_tol=0.)
    assert math.isclose(float(bound.max()),ch["raw_bound_max"],abs_tol=1e-12,rel_tol=0.)
    if bool(safe.any()):assert bool((drift[safe]<=estimate[safe]+1e-6).all())
    return B0,dense,quant

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1;samples=[];totals={}
    for r in rows:
        sample={}
        for mode,a in r["arms"].items():
            t=a["training"];p=r["new_pilot"]
            assert t["physical_ticks"]==p["physical_ticks"] and [v["frame_tick_ids"] for v in t["physical_receipts"]]==[v["frame_tick_ids"] for v in p["physical_receipts"]]
            s=dict(calls=0,actual_credit_ticks=0,quant_calls=0,fallback_calls=0,dense_bytes=0,encoded_bytes=0,actual_transport_bytes=0,
                accounted_metadata_bytes=0,actual_branch_changes_if_quant=0,max_frozen_raw_bound=0.,max_actual_raw_error=0.,max_admitted_row_l1=0.,
                certified_rows=0,total_rows=0,uncertain_rows=0,prior_same_source_admitted=0,extra_same_source_admitted=0)
            for v,c in zip(a["credit_rows"],a["certificates"],strict=True):
                x=torch.tensor(v["raw"],dtype=torch.float32);used=torch.tensor(v["used"],dtype=torch.float32)
                assert data_sha256(x)==v["raw_sha256"] and data_sha256(used)==v["used_sha256"]
                assert c["ticks"]==v["ticks"] and c["dense_bytes"]==v["dense_bytes"] and c["encoded_bytes"]==v["wire_bytes"]
                assert c["accounted_tick_shape_metadata_bytes"]==8*len(c["ticks"])+8
                assert c["used_quant"]==(c["policy"]=="observe" or c["admitted"])
                assert c["actual_transport_bytes"]==(c["encoded_bytes"] if c["used_quant"] else c["dense_bytes"])
                wire=bytes.fromhex(v["wire_hex"]);codes=[(a>>i)&3 for a in wire for i in (0,2,4,6)]
                n=x.numel();assert len(wire)==(n+3)//4 and not any(k==3 for k in codes[:n]) and not any(codes[n:])
                q=torch.tensor([0. if k==0 else v["scale"] if k==1 else -v["scale"] for k in codes[:n]],dtype=torch.float32).reshape_as(x)
                assert torch.equal(used,q if c["used_quant"] else x) and v["physical_ticks_added"]==0 and v["expected_used_sha256"]==v["actual_after_sha256"]
                if not c["used_quant"]:assert v["dense_proposal_sha256"]==v["actual_after_sha256"]
                c["scale"]=v["scale"]
                checked=[independent_channel(ch,x,q,c) for ch in c["channels"]]
                assert data_sha256([b for b,d,q in checked])==v["actual_base_sha256"]
                assert data_sha256([d for b,d,q in checked])==v["dense_proposal_sha256"]
                assert data_sha256([q if c["used_quant"] else d for b,d,q in checked])==v["actual_after_sha256"]
                assert c["admitted"]==all(ch["admitted"] for ch in c["channels"])
                if c["policy"]=="residual_guard":
                    assert c["worst_admitted"]==all(ch["worst_admitted"] for ch in c["channels"])
                    s["prior_same_source_admitted"]+=c["worst_admitted"];s["extra_same_source_admitted"]+=c["admitted"] and not c["worst_admitted"]
                for ch in c["channels"]:
                    assert ch["raw_error_max"]<=ch["raw_bound_max"]+1e-12
                    assert 0<=ch["certified_rows"]<=ch["stable_rows"]<=ch["total_rows"]
                    assert ch["branch_uncertain"]==ch["total_rows"]-ch["stable_rows"]
                    if ch["admitted"]:assert ch["actual_branch_changes"]==0 and ch["actual_max_row_l1"]<=c["cap"]+1e-6
                    s["actual_branch_changes_if_quant"]+=ch["actual_branch_changes"]
                    s["max_frozen_raw_bound"]=max(s["max_frozen_raw_bound"],ch["raw_bound_max"]);s["max_actual_raw_error"]=max(s["max_actual_raw_error"],ch["raw_error_max"])
                    if c["admitted"]:s["max_admitted_row_l1"]=max(s["max_admitted_row_l1"],ch["actual_max_row_l1"])
                    s["certified_rows"]+=ch["certified_rows"];s["total_rows"]+=ch["total_rows"];s["uncertain_rows"]+=ch["branch_uncertain"]
                s["calls"]+=1;s["actual_credit_ticks"]+=len(c["ticks"]);s["quant_calls"]+=c["used_quant"];s["fallback_calls"]+=not c["used_quant"]
                s["dense_bytes"]+=c["dense_bytes"];s["encoded_bytes"]+=c["encoded_bytes"];s["actual_transport_bytes"]+=c["actual_transport_bytes"]
                s["accounted_metadata_bytes"]+=c["accounted_tick_shape_metadata_bytes"]
            assert len(a["credit_rows"])==len(a["certificates"])
            agg=totals.setdefault(mode,{k:0 for k in s})
            for k,v in s.items():
                if k.startswith("max_"):agg[k]=max(agg[k],v)
                else:agg[k]+=v
            s["language"]=counts(a["evaluation"]);sample[mode]=s
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_NATIVE_SIGNED_RESIDUAL_MESH_CERTIFICATE",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res["totals"],indent=2))
if __name__=="__main__":main()
