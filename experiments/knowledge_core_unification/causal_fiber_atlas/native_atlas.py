"""RFC25 native integrated Flat physical-tick adapter (engineered tiny CPU owner)."""
import argparse,copy,hashlib,json,random,sys
from pathlib import Path
import numpy as np
from fiber import *
from experiment import SCOPE,SCENES,scenes,cases,verify

class NativePlant:
    def __init__(self,seed):
        import torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tests"))
        from nightlab_native_fixtures import owner
        from ziwago.organism.trainer_handoff import data_sha256
        self.torch=torch;self.digest=data_sha256;self.seed=seed;self.core=owner(seed)
        c=self.core
        c.learning_enabled=False;c.life.learning_enabled=False;c.online_learning_enabled=False
        c.dialogue_writes_enabled=False;c.spiking_language_loop.learning_enabled=False
        c.moe_cortex.capture_zone_afferents=True
        rng=np.random.default_rng(seed)
        with torch.no_grad():
            for col in c.moe_cortex.columns:
                col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.25
                col.dendrite.w_syn.zero_();col.dendrite.alpha.zero_()
                col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_()
                col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
                for i in range(D):
                    col.w_ff.w_slow[i*32:(i+1)*32,i]=torch.tensor(rng.uniform(.65,5.25,32),dtype=col.w_ff.w_slow.dtype)
            for _ in range(2):
                c.life.tick(c,torch.tensor(rng.uniform(.36,.60,W),dtype=torch.float32),hippocampal_learning_override=False)
            for col in c.moe_cortex.columns:
                p=col.pyr;phases=[]
                for _ in range(D):
                    q=float(rng.uniform(.20,.70));phases.extend(rng.choice([0,1,2],32,p=[q,(1-q)/2,(1-q)/2]))
                p.refr.copy_(torch.tensor(phases,dtype=p.refr.dtype).reshape_as(p.refr))
                offset=torch.tensor(rng.uniform(-4,4,N),dtype=p.theta.dtype).reshape_as(p.theta)
                p.theta.add_(offset);p.theta_base.add_(offset)
        self.root_snapshot,self.root_rng,self.root=self.capture()
    def rng(self):
        return self.torch.random.get_rng_state().clone(),random.getstate(),np.random.get_state()
    def state_pin(self,state=None,rng=None):
        state=self.core.export_runtime_state() if state is None else state
        t,p,n=self.rng() if rng is None else rng
        return self.digest((state,t,p,(n[0],n[1].tobytes(),int(n[2]),int(n[3]),float(n[4]))))
    def capture(self):
        st=self.core.export_runtime_state();r=self.rng();return st,r,self.state_pin(st,r)
    def restore(self,st,r,want):
        self.core.load_runtime_state(copy.deepcopy(st),remove_missing_attributes=True,_transactional=False)
        t,p,n=r
        self.torch.random.set_rng_state(t.clone());random.setstate(p);np.random.set_state(n)
        need(self.state_pin()==want,"exact integrated runtime & RNG rollback")
    @staticmethod
    def value(x):
        need(x is not None,"missing native observation")
        return x.detach().cpu().double().numpy().reshape(-1).copy()
    def comp(self,k):
        return np.concatenate([self.value(getattr(c.pyr,k)) for c in self.core.moe_cortex.columns])
    def context(self,sid):
        self.restore(self.root_snapshot,self.root_rng,self.root)
        c=self.core;raw=SCENES[sid][0];ids=tuple(c.encode_text(raw))
        need(" ".join(c.decode_token(i).strip().lower() for i in ids)==raw,"codec roundtrip")
        q=self.value(c.compute_stimulus_vec64(list(ids)))
        vectors=[self.value(c.get_vec64(i)) for i in ids]
        self.source=Source(sid,0,raw,ids,(ids[1],ids[3]),hashlib.sha256(raw.encode()).hexdigest(),
                           q,np.stack([vectors[1],vectors[3]]),vectors[2])
        rng=np.random.default_rng(self.seed*31+ids[0])
        base=rng.uniform(.44,.56,(T,W))
        base[:GOAL_T]+=.04*q/np.max(np.abs(q))
        base[GOAL_T:]=.50
        self.base=base
        self.snapshot,self.random_state,self.anchor=self.capture()
        self.start=int(c.moe_cortex.global_clock_tick)
        return self.source
    def run(self,a):
        c=self.core;self.restore(self.snapshot,self.random_state,self.anchor)
        vals={k:[] for k in SHAPES};ticks=[]
        try:
            with self.torch.no_grad():
                for j in range(T):
                    pre={"pre_refr":self.comp("refr"),"pre_energy":self.comp("energy"),"pre_soma":self.comp("v_s")}
                    x=self.torch.tensor(self.base[j]+a[j],dtype=self.torch.float32)
                    out=c.life.tick(c,x,hippocampal_learning_override=False)
                    need(len(out.zone_event_frames)==1,"one native physical event")
                    f=out.zone_event_frames[0]
                    need(int(f.tick_id)==self.start+j+1 and c.chemistry.tick==int(f.tick_id),"native cortex/chemistry clock")
                    need(c.chemistry.phase=="awake","awake measurement domain")
                    data={**pre,"input":self.value(x),"router":self.value(f.router_input),
                          "gates":self.value(f.zone_weights),"afferents":self.value(f.zone_afferents),
                          "mesh":self.value(f.mesh_activity),"source":self.value(f.mesh_final_source),
                          "spikes":self.value(f.spikes_by_zone),"zone_atp":self.value(c.chemistry.zone_atp),
                          "zone_ado":self.value(c.chemistry.zone_ado)}
                    for k in SHAPES:vals[k].append(data[k])
                    ticks.append(int(f.tick_id))
            end=self.state_pin()
        finally:self.restore(self.snapshot,self.random_state,self.anchor)
        return Trace(self.seed,self.root,self.anchor,self.source.witness,self.state_pin(),end,tuple(ticks),a,
                     tuple((k,np.stack(vals[k])) for k in SHAPES))

def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    raw={"schema":"rfc25.v1","scope":SCOPE,"cases":[]}
    for seed in DEV+HOLD:
        plant=NativePlant(seed)
        try:
            for sid in scenes(seed):
                src=plant.context(sid);row=cases(seed,src,plant.run);raw["cases"].append(row)
                print(seed,sid,"arms",len(row["arms"]),flush=True)
        finally:plant.core.close()
    a.out.write_text(json.dumps(raw,separators=(",",":"),allow_nan=False))
    result=verify(raw)
    a.out.with_name(a.out.stem+"-verified.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("verified",json.dumps(result["summary"],indent=2),flush=True)
    print("shadow ledger",json.dumps(result["ledger"]),"runtime_promotion False")
if __name__=="__main__":main()
