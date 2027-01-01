"""Measure added issued-source stamp/map protection vs unwrapped actual
TapeGate; same receipt batches, no inference claim. Cold cost separate.
"""
from time import perf_counter
from dataclasses import replace
import json,sys
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from ..purple_hkb_transfer_prior_jan01.fixture import family
from ..purple_hkb_boolean_route_jan01.fixture import build_split
from ..purple_hkb_scope_identifiability_jan01.fixture import PHASE_ROUTE
from .authority import Issuer
from .bench import tape_memory
from .scale_fixture import build_scale

def packet(s,prefix,group,revision):
    p=paired(s.tag+"-event-2",prefix+"-"+group,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time),revision=revision)
    return Write(p,revision-1)
def run(seed,scale=False):
    a,b=family(seed+1),family(seed+2)
    raw=build_scale(seed,a,b)if scale else build_split(seed,a,b,PHASE_ROUTE,"structured",True)
    protected=build_scale(seed,a,b)if scale else build_split(seed,a,b,PHASE_ROUTE,"structured",True)
    bootstrap=[]
    for field in ("gate","guard"):
        g=getattr(protected,field);before=tape_memory(g);t=perf_counter();w=Issuer(g);ms=(perf_counter()-t)*1000;setattr(protected,field,w);after=tape_memory(w)
        bootstrap.append(dict(which=field,ms=ms,extra_heap=after["total_heap"]-before["total_heap"],before=before["total_heap"],after=after["total_heap"]))
    metrics=[]
    def pair(which,oplist,label):
        res=[None,None]
        order=(0,1)if len(metrics)%2==0 else(1,0)
        for j in order:
            owner=(raw,protected)[j];ops=oplist[j]
            gate=getattr(owner,which);t=perf_counter();x=gate.transact(ops);wall=(perf_counter()-t)*1000
            res[j]=dict(wall_ms=wall,source_ms=x["source_ms"],tape_ms=x["tape_ms"],writes=x["writes"])
        r=getattr(raw,which);p=getattr(protected,which)
        assert r.tape.global_proof()==p.tape.global_proof() and r.tape.roots_for(8)==p.tape.roots_for(8)
        metrics.append(dict(label=label,which=which,receipts=len(oplist[0]),raw=res[0],protected=res[1],exact=True))
    for which,samples,prefix in (("gate","fit",f"w{seed}-fit"),("guard","guard_samples",f"w{seed}-guard-cal")):
        ss=[getattr(b,samples)for b in (raw,protected)]
        for idx,n,label in ((0,1,"narrow"),(1,24,"wide"),(25,1,"narrow2")):
            ops=[[packet(s,prefix,g,1)for s in x[idx:idx+n]for g in ("red","blue")]for x in ss]
            pair(which,ops,label)
        rev=[]
        for b,z in zip((raw,protected),ss):
            gate=getattr(b,which);s=z[25];sid=s.tag+"-event-2."+prefix+"-red";rev.append([Revoke(_receipt(gate.owner._active[sid][0]))])
        pair(which,rev,"revoke")
        pair(which,[[packet(x[25],prefix,"red",2)]for x in ss],"reacquire")
    # Same actual partial transaction rollback under both mechanisms.
    for b in (raw,protected):
        g=b.gate;s=b.fit[26];prefix=f"w{seed}-fit";root=g.tape.roots;token=g.tape.token;epoch=g.owner._atlas.epoch
        try:g.transact([packet(s,prefix,"red",1),replace(packet(s,prefix,"blue",1),expected_prior=99)])
        except ValueError:pass
        else:raise AssertionError("partial actual source commit")
        assert g.tape.roots is root and g.tape.token is token and g.owner._atlas.epoch==epoch and g.tape.current()
    checks=[exact_tape(g.tape,True)for b in (raw,protected)for g in (b.gate,b.guard)]
    return dict(seed=seed,scale=scale,counts=[len(raw.fit),len(raw.cal),len(raw.guard_samples)],bootstrap=bootstrap,updates=metrics,rollback_exact=True,checks=checks)
if __name__=="__main__":print(json.dumps(run(int(sys.argv[1]),"scale"in sys.argv)),flush=True)
