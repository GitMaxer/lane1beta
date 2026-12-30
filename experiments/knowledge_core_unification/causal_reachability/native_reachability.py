"""Actual CPU Cortex/Mesh trace adapter. No source/production state mutation."""
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
from reachability import T,DIM,SHAPES,Trace,experiment,frozen,need,verify_report


class NativePlant:
    def __init__(self,seed):
        import torch
        from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
        from ziwago.organism.trainer_handoff import data_sha256
        self.torch=torch;self.digest=data_sha256;self.seed=seed
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        self.moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=8,seed=seed,collect_telemetry=True)
        self.moe.capture_zone_afferents=True
        rng=np.random.default_rng(seed)
        with torch.no_grad():
            for col in self.moe.columns:
                col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
                col.dendrite.w_syn.zero_();col.dendrite.alpha.zero_()
                col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_()
                col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
                for c in range(4):
                    col.w_ff.w_slow[8*c:8*(c+1),c]=torch.tensor(rng.uniform(4.5,5.5,8),dtype=col.w_ff.w_slow.dtype)
                col.w_rec.w_slow.zero_();col.w_fb.w_slow.zero_()
            for _ in range(2):
                self.moe.step(torch.tensor(rng.uniform(.25,.55,8),dtype=torch.float32),learn=False)
        self.base=rng.uniform(.35,.55,(T,8));self.base[-1]=np.array([.75,0.,0.,0.,0.,0.,0.,0.])
        self.snapshot=self.moe.export_state_dict()
        self.rng=self.capture_rng();self.anchor=self.state_pin();self.clock=int(self.moe.global_clock_tick)

    def capture_rng(self):
        return (self.torch.random.get_rng_state().clone(),random.getstate(),np.random.get_state())

    def state_pin(self):
        t,p,n=self.capture_rng()
        return self.digest((self.moe.export_state_dict(),t,p,(n[0],n[1].tobytes(),int(n[2]),int(n[3]),float(n[4]))))

    def restore(self):
        self.moe.load_state_dict(copy.deepcopy(self.snapshot),remove_missing_attributes=True)
        t,p,n=self.rng
        self.torch.random.set_rng_state(t.clone());random.setstate(p);np.random.set_state(n)
        need(self.state_pin()==self.anchor,"native exported owner and RNG rollback mismatch")

    def run(self,schedule):
        d=frozen(schedule,(T,8));self.restore()
        x=self.base+d
        # Diagnostic contrast is computed from a float32 measured baseline.
        # Canonicalize roundoff at the two legitimate domain boundaries.
        need(np.min(x)>=-6e-8 and np.max(x)<=1+6e-8,"native input domain")
        x=np.clip(x,0,1);rows={k:[] for k in SHAPES};ticks=[]
        def value(t):
            need(t is not None,"missing native observation")
            return t.detach().cpu().double().numpy().reshape(-1).copy()
        try:
            with self.torch.no_grad():
                for v in x:
                    out=self.moe.step(self.torch.tensor(v,dtype=self.torch.float32),learn=False)
                    need(len(out.zone_event_frames)==1,"one observed physical frame")
                    f=out.zone_event_frames[0]
                    need(f.tick_id==self.clock+len(ticks)+1,"physical clock")
                    got=value(f.router_input)
                    need(np.array_equal(got,v.astype(np.float32).astype(np.float64)),"actual router consumption")
                    data={"router":got,"gates":value(f.zone_weights),"afferents":value(f.zone_afferents),
                          "spikes":value(f.spikes_by_zone),"mesh":value(f.mesh_activity),"source":value(f.mesh_final_source)}
                    for name,attribute in (("somatic","v_s"),("basal","v_d"),("apical","v_a"),("threshold","theta"),
                                           ("refractory","refr"),("ff_current","last_i_ff"),("energy","energy")):
                        data[name]=np.concatenate([value(getattr(c.pyr,attribute)) for c in self.moe.columns])
                    for k in SHAPES:rows[k].append(data[k])
                    ticks.append(int(f.tick_id))
            end=self.state_pin()
        finally:self.restore()
        return Trace(self.seed,self.anchor,self.state_pin(),end,tuple(ticks),d,
                     tuple((k,np.stack(rows[k])) for k in SHAPES))


def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    scope="actual fresh disposable CPU Cortex/Mesh with layer observations; fixture A/B, no language"
    report=experiment(NativePlant,scope)
    # Write only a fully assembled and independently replayed report.
    verify_report(report)
    a.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False))
    print("torch:",torch.__version__,"native integrity PASS")
    print("frozen programs:",report["policy"]["programs"])
    print("qualification:",report["component_qualification"],"independent:",report["independent"])
    for seed,atlas in report["layer_atlas"].items():print("FIT",seed,"minimum observed dose costs",atlas["minimum_observed_cost"])
    for stage in ("calibration","held"):print(stage, {r:(v["accepted"],v["mean_relative"]) for r,v in report[stage]["roles"].items()})
    print("runtime promotion:",report["runtime_promotion"])
if __name__=="__main__":main()
