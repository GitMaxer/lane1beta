"""Structured, synthetic factorial worlds and independently measured two-hop chains."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .composition import Frame,Signature,Quartet,learn,held_report,rows
from .composition_topology import Topology,ChainEvent,Cue
from .semantic_atlas import _sha
from .resonant_binding import MetabolicState

def world(seed):
    rng=np.random.default_rng(seed)
    q=np.linalg.qr(rng.normal(size=(64,64)))[0][:,:4]
    frames=[Frame("composition-"+str(seed),i,1,_sha([seed,i])) for i in range(1,6)]
    a,b,c,d,e=frames
    first=Signature(a,b,c,"detached","combine")
    second=Signature(c,d,e,"detached","combine")
    def f(x,y):return x+.6*y+.45*np.roll(x,1)*y
    def linear(x,y):return x+.6*y
    def build(sig,tag,fn=f,amp=1.,shift=False):
        result=[]
        for part,count in enumerate((48,32,32,48)):
            groups=[]
            for i in range(count):
                g=_sha([seed,tag,part,i]);left=rng.uniform(-amp,amp,(2,4));right=rng.uniform(-1,1,(2,4))
                outcomes=[q@fn(x,y) for x in left for y in right]
                if shift and part in (2,3):outcomes=[v+q@np.full(4,2.) for v in outcomes]
                groups.append(Quartet(sig,g,tuple(_sha([g,j]) for j in range(8)),tuple(q@x for x in left),
                                       tuple(q@y for y in right),tuple(outcomes)))
            result.append(tuple(groups))
        return result
    def chain(tag,n,shift=False):
        events=[]
        for i in range(n):
            g=_sha([seed,tag,i]);x,y,z=rng.uniform(-.55,.55,(3,4));mid=f(x,y);out=f(mid,z)
            if shift:out=out+1
            events.append(ChainEvent(first,second,g,tuple(_sha([g,j]) for j in range(5)),q@x,q@y,q@mid,q@z,q@out))
        return events
    return first,second,build(first,"first"),build(second,"second",amp=1.8),build(first,"additive",linear),build(first,"shift",shift=True),chain

def run(seed):
    first,second,p1,p2,pa,ps,chain=world(seed)
    topo=Topology(first.left.namespace)
    a,ar,base=topo.install(first,*p1[:3],expected=topo.digest())
    b,br,base2=topo.install(second,*p2[:3],expected=topo.digest())
    av=held_report(a,base,p1[3]);bv=held_report(b,base2,p2[3])
    additive,adr,adb=learn(first,*pa[:3]);shift,sr,sb=learn(first,*ps[:3])
    # Deliberately swapped operands with the original same-coordinate basis.
    l,r,y=rows(p1[3]);z,support=a.model.predict(r,l)
    swap=float(np.sqrt(np.mean(np.sum((z-y)**2,axis=1)))/a.model.scale)
    result={"first":ar,"first_held":av,"second":br,"second_held":bv,
            "additive":adr,"additive_held":held_report(additive,adb,pa[3]),
            "shifted":sr,"shifted_held":held_report(shift,sb,ps[3]),"swapped_outcome_rmse":swap}
    if not (a.qualified and b.qualified):return result
    ccal=chain("chain-cal",32);ch=chain("chain-held",32);proof,pr=topo.qualify_path(a.digest,b.digest,ccal,expected=topo.digest())
    result["path_cal"]=pr
    if not proof.qualified:return result
    result["path_held"]=topo.evaluate_path(proof,ch)
    def cues(ev):
        return (Cue(first.left,ev.left,ev.sources[0]),Cue(first.right,ev.right,ev.sources[1]),Cue(second.right,ev.side,ev.sources[3]))
    before=topo.digest();good=low=0;errors=[]
    for ev in ch:
        hi=topo.navigate(cues(ev),second.target,MetabolicState(.9,.1),"detached")
        lo=topo.navigate(cues(ev),second.target,MetabolicState(.5,.4),"detached")
        good+=hi["status"]=="candidate";low+=lo["point"] is None
        if hi["point"] is not None:errors.append(float(np.linalg.norm(np.asarray(hi["point"])-ev.target)/b.model.scale))
    result["navigate"]={"n":len(ch),"candidate":good,"low_refused":low,"max_error":max(errors,default=None),"unchanged":before==topo.digest()}
    # Revision is trained with new source groups; a detached independently
    # verified repeat world is unnecessary here; install fresh equivalent
    # group receipts from genuinely newly generated data via the additive arm
    # (different observed operator law). Old path cannot be reused.
    old_read=a.compose(ch[0].left,ch[0].right)
    new,nr,_=topo.install(first,*pa[:3],expected=topo.digest())
    result["revision"]={"qualified":new.qualified,"old_exact":topo.historical(a.digest).compose(ch[0].left,ch[0].right)==old_read,
                        "old_path_retained":topo.evaluate_path(proof,ch)==result["path_held"],
                        "current_path_status":topo.navigate(cues(ch[0]),second.target,MetabolicState(.9,.1),"detached")["status"],
                        "new_revision":new.revision}
    restored=Topology.restore(topo.snapshot())
    result["snapshot_exact"]=restored.digest()==topo.digest() and restored.historical(a.digest).compose(ch[0].left,ch[0].right)==old_read
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[2091,2092,2093]);a=p.parse_args()
    o={"scope":"authored synthetic factorial relations and detached topology; not native semantics","seeds":{}}
    for seed in a.seeds:
        r=run(seed);o["seeds"][str(seed)]=r
        print(seed,"first",r["first"]["mode"],r["first"]["qualified"],r["first_held"]["raw"],
              "second",r["second"]["qualified"],"additive",r["additive"]["mode"],r["additive"]["qualified"],
              "shift",r["shifted"]["qualified"],"path",r.get("path_held"),"revision",r.get("revision"),flush=True)
    a.out.write_text(json.dumps(o,indent=2,allow_nan=False))
if __name__=="__main__":main()
