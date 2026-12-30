"""Actual integrated Flat threshold receipt adapter; reuse frozen RFC25 fixture."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from morphogenesis import *
from experiment26 import SCOPE,SCHEMA,collect_case,verify
from native_atlas import NativePlant

class ThresholdPlant(NativePlant):
    def context(self,sid):
        self.restore(self.root_snapshot,self.root_rng,self.root)
        c=self.core;raw=SCENES26[sid][0];ids=tuple(c.encode_text(raw))
        need(" ".join(c.decode_token(i).strip().lower() for i in ids)==raw,"codec roundtrip")
        q=self.value(c.compute_stimulus_vec64(list(ids)))
        vectors=[self.value(c.get_vec64(i)) for i in ids]
        self.source=Source(sid,0,raw,ids,(ids[1],ids[3]),hashlib.sha256(raw.encode()).hexdigest(),
                           q,np.stack([vectors[1],vectors[3]]),vectors[2])
        rng=np.random.default_rng(self.seed*31+ids[0]);base=rng.uniform(.44,.56,(T,W))
        base[:GOAL_T]+=.04*q/np.max(np.abs(q));base[GOAL_T:]=.50
        self.base=base;self.snapshot,self.random_state,self.anchor=self.capture()
        self.start=int(c.moe_cortex.global_clock_tick)
        return self.source
    def run(self,a):
        c=self.core;self.restore(self.snapshot,self.random_state,self.anchor)
        vals={k:[] for k in SHAPES};ticks=[];physical=[]
        try:
            with self.torch.no_grad():
                for j in range(T):
                    pre={"pre_refr":self.comp("refr"),"pre_energy":self.comp("energy"),"pre_soma":self.comp("v_s")}
                    x=self.torch.tensor(self.base[j]+a[j],dtype=self.torch.float32)
                    out=c.life.tick(c,x,hippocampal_learning_override=False,capture_refractory_dwell=True)
                    need(len(out.zone_event_frames)==1,"one native physical event")
                    f=out.zone_event_frames[0]
                    need(int(f.tick_id)==self.start+j+1 and c.chemistry.tick==int(f.tick_id),"native cortex/chemistry clock")
                    need(c.chemistry.phase=="awake","awake measurement domain")
                    data={**pre,"input":self.value(x),"router":self.value(f.router_input),
                          "gates":self.value(f.zone_weights),"afferents":self.value(f.zone_afferents),
                          "mesh":self.value(f.mesh_activity),"source":self.value(f.mesh_final_source),
                          "spikes":self.value(f.spikes_by_zone),"zone_atp":self.value(c.chemistry.zone_atp),
                          "zone_ado":self.value(c.chemistry.zone_ado)}
                    evidence=f.refractory_dwell_by_zone
                    active=tuple(int(i) for i in f.active_zone_ids)
                    need(isinstance(evidence,dict) and set(evidence)==set(active),"active zone threshold provenance")
                    mat=np.zeros((Z,len(DKEY)))
                    for i in active:
                        r=evidence[i];stats=c.moe_cortex.columns[i].last_phase1_stats
                        need(r["valid"] is True and r["tick_id"]==int(f.tick_id) and r["cell_count"]==N,
                             "current comparator evidence")
                        mat[i]=[1,r["finite_count"],r["supra_count"],r["refractory_blocked_supra_count"],
                                r["metabolic_blocked_supra_count"],r["emitted_supra_count"],
                                stats["soma_threshold_near_fraction"],stats["soma_threshold_gap_mean"]]
                    physical.append(mat)
                    for k in SHAPES:vals[k].append(data[k])
                    ticks.append(int(f.tick_id))
            end=self.state_pin()
        finally:self.restore(self.snapshot,self.random_state,self.anchor)
        # restore() already checks a fresh complete digest against self.anchor;
        # avoid exporting the identical snapshot a second time.
        t=Trace(self.seed,self.root,self.anchor,self.source.witness,self.anchor,end,tuple(ticks),a,
                     tuple((k,np.stack(vals[k])) for k in SHAPES))
        return ThresholdTape(t,np.stack(physical))

def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    raw={"schema":SCHEMA,"scope":SCOPE,"cases":[]}
    for seed in DEV26+HOLD26:
        plant=ThresholdPlant(seed)
        try:
            for sid in contexts(seed):
                src=plant.context(sid);row=collect_case(seed,src,plant.run);raw["cases"].append(row)
                print(seed,sid,"arms",len(row["arms"]),flush=True)
        finally:plant.core.close()
    a.out.write_text(json.dumps(raw,separators=(",",":"),allow_nan=False))
    result=verify(raw)
    a.out.with_name(a.out.stem+"-verified.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("verified",json.dumps(result["summary"],indent=2),flush=True)
    print("research advantage",json.dumps(result["research_advantage"]))
    print("shadow ledger",json.dumps(result["shadow"]),"runtime_promotion False")
if __name__=="__main__":main()
