"""Actual MoE/Cortex/Mesh event receipt adapter for an engineered CPU fixture."""
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
from geometry import (Trace, T, N, WIDTH, WINDOW, AMP, CONTEXTS, SHAPES,
                      experiment, verify, need)


class NativePlant:
    def __init__(self,seed):
        import torch
        from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
        from ziwago.organism.trainer_handoff import data_sha256
        self.torch=torch; self.digest=data_sha256; self.seed=seed
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=WIDTH,
                                          seed=seed,collect_telemetry=True)
        self.moe.capture_zone_afferents=True
        rng=np.random.default_rng(seed)
        with torch.no_grad():
            for col in self.moe.columns:
                col.pyr.cfg.stochastic=False
                col.pyr.cfg.c_m=.25
                col.dendrite.w_syn.zero_(); col.dendrite.alpha.zero_()
                col.w_ff.w_slow.zero_(); col.w_ff.w_fast.zero_()
                col.w_ff.mask.fill_(True); col.w_ff.enable_block_sparse=False
                for i in range(4):
                    col.w_ff.w_slow[i*8:(i+1)*8,i]=torch.tensor(
                        rng.uniform(.65,5.25,8),dtype=col.w_ff.w_slow.dtype)
                # Retain initialized recurrent/feedback synapses and Mesh.
            for _ in range(2):
                self.moe.step(torch.tensor(rng.uniform(.36,.60,WIDTH),dtype=torch.float32),learn=False)
            # Controlled staggered initial conditions, never altered inside an arm.
            for col in self.moe.columns:
                p=col.pyr
                phases=[]
                for i in range(4):
                    q=float(rng.uniform(.20,.70))
                    phases.extend(rng.choice([0,1,2],8,p=[q,(1-q)/2,(1-q)/2]))
                p.refr.copy_(torch.tensor(phases,dtype=p.refr.dtype).reshape_as(p.refr))
                offset=torch.tensor(rng.uniform(-4,4,32),dtype=p.theta.dtype).reshape_as(p.theta)
                p.theta.add_(offset); p.theta_base.add_(offset)
        self.base={}
        for c in CONTEXTS:
            x=rng.uniform(.44,.56,(T,WIDTH))
            x[:WINDOW,0:2]+= .04 if c=="c0" else -.04
            x[:WINDOW,2:4]+= -.04 if c=="c0" else .04
            x[-2:]=np.array([.50,.50,.50,.50,.35,.35,.35,.35])
            self.base[c]=x
        self.snapshot=self.moe.export_state_dict()
        self.rng=self.capture_rng(); self.anchor=self.state_pin(); self.clock=int(self.moe.global_clock_tick)

    def capture_rng(self):
        return (self.torch.random.get_rng_state().clone(),random.getstate(),np.random.get_state())

    def state_pin(self):
        t,p,n=self.capture_rng()
        return self.digest((self.moe.export_state_dict(),t,p,
                            (n[0],n[1].tobytes(),int(n[2]),int(n[3]),float(n[4]))))

    def restore(self):
        self.moe.load_state_dict(copy.deepcopy(self.snapshot),remove_missing_attributes=True)
        t,p,n=self.rng
        self.torch.random.set_rng_state(t.clone());random.setstate(p);np.random.set_state(n)
        need(self.state_pin()==self.anchor,"native exported owner and RNG rollback mismatch")

    @staticmethod
    def value(x):
        need(x is not None,"missing physical observation")
        return x.detach().cpu().double().numpy().reshape(-1).copy()

    def compartment(self,name):
        return np.concatenate([self.value(getattr(c.pyr,name)) for c in self.moe.columns])

    def run(self,context,program):
        self.restore()
        vals={k:[] for k in SHAPES}; ticks=[]; pre_r=[];pre_e=[]
        d=np.zeros((T,WIDTH));fired=False
        try:
            with self.torch.no_grad():
                for t in range(T):
                    r,e=self.compartment("refr"),self.compartment("energy")
                    pre_r.append(r);pre_e.append(e)
                    if program is not None and program.decision(t,fired,r,e):
                        d[t]=AMP*program.direction();fired=True
                    v=self.base[context][t]+d[t]
                    need(np.min(v)>=0 and np.max(v)<=1,"input domain")
                    out=self.moe.step(self.torch.tensor(v,dtype=self.torch.float32),learn=False)
                    need(len(out.zone_event_frames)==1,"one observed physical frame")
                    f=out.zone_event_frames[0]
                    need(f.tick_id==self.clock+t+1,"physical clock")
                    got=self.value(f.router_input)
                    need(np.array_equal(got,v.astype(np.float32).astype(np.float64)),"actual router consumption")
                    data={"router":got,"gates":self.value(f.zone_weights),
                          "afferents":self.value(f.zone_afferents),"mesh":self.value(f.mesh_activity),
                          "source":self.value(f.mesh_final_source),"spikes":self.value(f.spikes_by_zone)}
                    for k,a in (("somatic","v_s"),("basal","v_d"),("apical","v_a"),
                                ("threshold","theta"),("refractory","refr"),("ff_current","last_i_ff"),
                                ("energy","energy"),("ca","ca"),("ado","ado_i")):
                        data[k]=self.compartment(a)
                    for k in SHAPES:vals[k].append(data[k])
                    ticks.append(int(f.tick_id))
            end=self.state_pin()
        finally:
            self.restore()
        return Trace(self.seed,context,self.anchor,self.state_pin(),end,tuple(ticks),d,
                     np.stack(pre_r),np.stack(pre_e),tuple((k,np.stack(vals[k])) for k in SHAPES))


def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    scope="actual CPU MoE/Cortex/Mesh; engineered asynchronous fixture roles, no language or global chemistry"
    report=experiment(NativePlant,scope)
    a.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False))
    r=verify(report)["result"]
    print("torch:",torch.__version__,"native integrity PASS")
    print("counts:",r["counts"],"independent:",r["independent"],"heterogeneous:",r["heterogeneous"])
    print("policy:",report["policy"]["contexts"])
    print("qualifications:",r["qualification"],"event advantage:",r["event_advantage"])
    print("matched event vs fixed:",r["event_vs_fixed"])
    print("runtime promotion False")
if __name__=="__main__":main()
