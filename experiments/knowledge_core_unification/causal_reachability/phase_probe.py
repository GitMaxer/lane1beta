"""RFC23-S1 fresh-owner phase ablation, independently preregistered."""
import argparse
import json
from pathlib import Path
import numpy as np
from reachability import T,DIM,DIRECTIONS,SHAPES,Trace,off,frozen,match,repeat,need,pin,rms
from native_reachability import NativePlant

SEEDS=(2361,2363,2369,2371)
AMPS=(.12,.30)
MODES=("t1","t2","t3","long","ready")


def static(direction,amp,mode):
    need(mode in MODES[:-1],"static phase")
    d=np.zeros((T,8));v=frozen(direction,(DIM,))*amp
    if mode=="long":d[:3,:DIM]=v
    else:d[int(mode[1])-1,:DIM]=v
    return d


def should_fire(refr,t,already):
    a=frozen(refr,(64,))
    return bool(not already and t<3 and np.mean(a<=0)>=.95)


class PhasePlant(NativePlant):
    def run_ready(self,direction,amp):
        """Read current refractory before each step; never observe future."""
        d=np.zeros((T,8));self.restore()
        vals={k:[] for k in SHAPES};ticks=[];pre=[];already=False
        def value(t):
            need(t is not None,"missing native observation")
            return t.detach().cpu().double().numpy().reshape(-1).copy()
        def compartment(name):
            return np.concatenate([value(getattr(c.pyr,name)) for c in self.moe.columns])
        try:
            with self.torch.no_grad():
                for i in range(T):
                    a=compartment("refr");pre.append(a)
                    if should_fire(a,i,already):
                        d[i,:DIM]=direction*amp;already=True
                    v=self.base[i]+d[i]
                    need(np.min(v)>=0 and np.max(v)<=1,"input bound")
                    out=self.moe.step(self.torch.tensor(v,dtype=self.torch.float32),learn=False)
                    need(len(out.zone_event_frames)==1,"one observed physical frame")
                    f=out.zone_event_frames[0]
                    need(f.tick_id==self.clock+i+1,"physical clock")
                    got=value(f.router_input)
                    need(np.array_equal(got,v.astype(np.float32).astype(np.float64)),"actual router consumption")
                    data={"router":got,"gates":value(f.zone_weights),"afferents":value(f.zone_afferents),
                          "spikes":value(f.spikes_by_zone),"mesh":value(f.mesh_activity),"source":value(f.mesh_final_source)}
                    for name,attribute in (("somatic","v_s"),("basal","v_d"),("apical","v_a"),("threshold","theta"),
                                           ("refractory","refr"),("ff_current","last_i_ff"),("energy","energy")):
                        data[name]=compartment(attribute)
                    for k in SHAPES:vals[k].append(data[k])
                    ticks.append(int(f.tick_id))
            end=self.state_pin()
        finally:self.restore()
        t=Trace(self.seed,self.anchor,self.state_pin(),end,tuple(ticks),d,
                tuple((k,np.stack(vals[k])) for k in SHAPES))
        return t,np.stack(pre)


def case_keys():return [(i,s,a) for i in range(4) for s in (-1,1) for a in AMPS]


def key(i,s,a):return f"{i}:{s}:{a:.2f}"


def assess(tape):
    need(set(tape)=={str(s) for s in SEEDS},"fresh seed set")
    anchors=set();baselines=[];rows=[]
    for seed in SEEDS:
        rec=tape[str(seed)];z=Trace.from_record(rec["off"]);repeat(z,Trace.from_record(rec["repeat"]))
        need(z.owner==seed and z.anchor not in anchors,"independent anchor");anchors.add(z.anchor)
        baselines.append(z.layer("mesh"))
        need(set(rec["cases"])=={key(*c) for c in case_keys()},"case inventory")
        for i,s,a in case_keys():
            c=rec["cases"][key(i,s,a)]
            need(set(c)==set(MODES)|{"pre_refractory"},"complete cases")
            arms={m:Trace.from_record(c[m]) for m in MODES}
            direction=s*DIRECTIONS[i]
            for m in MODES[:-1]:match(z,arms[m],static(direction,a,m))
            pre=frozen(c["pre_refractory"],(T,64));ready=arms["ready"]
            need(np.array_equal(pre[1:],ready.layer("refractory")[:-1]),"pre/post refractory continuity")
            expected=np.zeros((T,8));fired=False
            for t in range(T):
                if should_fire(pre[t],t,fired):expected[t,:DIM]=a*direction;fired=True
            match(z,ready,expected)
            nz=np.flatnonzero(np.linalg.norm(expected,axis=1)>0)
            m={n:arms[n].layer("mesh") for n in MODES};b=z.layer("mesh")
            costs={n:float(np.sum(arms[n].schedule**2)) for n in MODES}
            diff={n:float(np.max(np.abs(v-m["long"]))) for n,v in m.items()}
            effect={n:rms(v[:-1]-b[:-1]) for n,v in m.items()}
            protected=rms(m["ready"][-1]-b[-1])
            deficit=float(np.maximum(0,z.layer("energy")-ready.layer("energy")).mean())
            ok=(effect["long"]>1e-6 and len(nz)==1 and diff["ready"]<=1e-6 and diff["t2"]<=1e-6
                and float(np.max(np.abs(m["t1"]-b)))<=1e-6 and float(np.max(np.abs(m["t3"]-b)))<=1e-6
                and protected<=.10 and deficit<=.05)
            rows.append({"seed":seed,"case":key(i,s,a),"ready_tick":int(nz[0]+1) if len(nz) else None,
                         "cost":costs,"effect":effect,"max_abs_vs_long":diff,"protected_drift":protected,
                         "energy_deficit":deficit,"accepted":bool(ok),
                         "spike_parity_ready_long":bool(np.array_equal(ready.layer("spikes"),arms["long"].layer("spikes")))})
    independent=all(np.max(np.abs(a-b))>1e-8 for i,a in enumerate(baselines) for b in baselines[:i])
    return {"cases":rows,"passed":sum(x["accepted"] for x in rows),"count":len(rows),
            "independent":bool(independent),"fixture_phase_equivalence":bool(independent and all(x["accepted"] for x in rows)),
            "runtime_promotion":False,"semantic_qualification":False}


def run(factory=PhasePlant):
    tape={}
    for seed in SEEDS:
        p=factory(seed);z=p.run(off());r={"off":z.record(),"repeat":p.run(off()).record(),"cases":{}}
        for i,s,a in case_keys():
            v=s*DIRECTIONS[i];c={m:p.run(static(v,a,m)).record() for m in MODES[:-1]}
            t,pre=p.run_ready(v,a);c["ready"]=t.record();c["pre_refractory"]=pre.tolist()
            r["cases"][key(i,s,a)]=c
        tape[str(seed)]=r
    result=assess(tape)
    report={"scope":"RFC23-S1 fresh actual CPU MoE; no semantic authority","tape":tape,"result":result}
    report["sha256"]=pin(report)
    return report


def verify(report):
    need(report["sha256"]==pin({k:v for k,v in report.items() if k!="sha256"}),"report SHA")
    result=assess(report["tape"])
    need(pin(result)==pin(report["result"]),"recomputed phase result")
    return result


def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    report=run();r=verify(report)
    a.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False))
    print("S1 cases",r["passed"],"/",r["count"],"phase equivalence",r["fixture_phase_equivalence"],"independent",r["independent"])
    print("ready ticks",{t:sum(c["ready_tick"]==t for c in r["cases"]) for t in (None,1,2,3)})
    print("maximum ready-v-long Mesh difference",max(c["max_abs_vs_long"]["ready"] for c in r["cases"]))
    print("runtime promotion False")
if __name__=="__main__":main()
