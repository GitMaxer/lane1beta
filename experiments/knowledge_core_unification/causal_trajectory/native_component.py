"""Fresh actual Cortex/Mesh execution; no teacher, no SLL, no acquired owner."""
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
from causal import Trace, experiment, frozen, need, DIM

# Evaluator-only reference interventions. They define observable fixture tasks,
# not acquired semantic knowledge, and are not passed into the bank.
REFERENCES={"A":np.array([.18,.08,-.06,0.]),"B":np.array([-.05,.02,.08,.19])}


class NativePlant:
    def __init__(self,seed):
        import torch
        from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
        from ziwago.organism.trainer_handoff import data_sha256
        self.torch=torch;self.digest=data_sha256;self.seed=seed
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        self.moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=8,seed=seed,collect_telemetry=True)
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
        self.base=rng.uniform(.35,.55,(3,8));self.base[2]=np.array([.75,0.,0.,0.,0.,0.,0.,0.])
        self.snapshot=self.moe.export_state_dict()
        self.rng=self.capture_rng();self.anchor=self.state_pin()
        self.clock=int(self.moe.global_clock_tick)

    def capture_rng(self):
        return (self.torch.random.get_rng_state().clone(),random.getstate(),np.random.get_state())

    def state_pin(self):
        t,p,n=self.capture_rng()
        return self.digest((self.moe.export_state_dict(),t,p,(n[0],n[1].tobytes(),int(n[2]),int(n[3]),float(n[4]))))

    def restore(self):
        self.moe.load_state_dict(copy.deepcopy(self.snapshot),remove_missing_attributes=True)
        t,p,n=self.rng
        self.torch.random.set_rng_state(t.clone());random.setstate(p);np.random.set_state(n)
        need(self.state_pin()==self.anchor,"native exported-state and RNG rollback mismatch")

    def run(self,delta):
        d=frozen(delta,(DIM,));self.restore()
        x=self.base.copy();x[0,:DIM]+=d
        mesh=[];ticks=[];inputs=[]
        try:
            with self.torch.no_grad():
                for v in x:
                    out=self.moe.step(self.torch.tensor(v,dtype=self.torch.float32),learn=False)
                    need(len(out.zone_event_frames)==1,"one observed physical frame")
                    frame=out.zone_event_frames[0]
                    need(frame.router_input is not None and frame.mesh_activity is not None,"native channels absent")
                    need(frame.tick_id==self.clock+len(ticks)+1,"physical clock")
                    got=frame.router_input.detach().cpu().double().numpy().reshape(-1).copy()
                    need(np.array_equal(got,v.astype(np.float32).astype(np.float64)),"actual router consumption")
                    inputs.append(got);ticks.append(int(frame.tick_id))
                    mesh.append(frame.mesh_activity.detach().cpu().double().numpy().reshape(-1).copy())
            end=self.state_pin()
        finally:self.restore()
        return Trace(self.seed,self.anchor,self.state_pin(),end,tuple(ticks),d,np.stack(inputs),np.stack(mesh))


def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    report=experiment(NativePlant,REFERENCES,scope="fresh actual disposable CPU MoE/Cortex/Mesh, fixture A/B actuator tasks")
    report["torch_version"]=torch.__version__
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("native component qualification:",report["component_consolidation"],"physical independence:",report["independent"])
    for stage in ("calibration","held"):
        print(stage,{k:(v["accepted"],v["mean_rmse"]) for k,v in report[stage]["roles"].items()})
    print("runtime promotion: False")
if __name__=="__main__":main()
