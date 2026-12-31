"""Controlled native ATP and adenosine interventions on fresh tiny owners."""
import argparse,json
from pathlib import Path
from metabolic import *
from native26 import ThresholdPlant

class MetabolicPlant(ThresholdPlant):
    def begin(self):
        src=self.context("hold6")
        self.base_snapshot,self.base_rng,self.base_anchor=self.snapshot,self.random_state,self.anchor
        self.paths=(("core","chemistry","attributes","zone_atp"),("core","chemistry","attributes","zone_ado"))
        self.base_mask=self.digest(self.base_snapshot,omit_paths=self.paths)
        self.base_atp=self.value(self.core.chemistry.zone_atp)
        self.base_ado=self.value(self.core.chemistry.zone_ado)
        return src
    def prepare(self,state):
        self.restore(self.base_snapshot,self.base_rng,self.base_anchor)
        f,g=factors(state);c=self.core.chemistry
        with self.torch.no_grad():
            if f!=1:c.zone_atp.mul_(f)
            if g!=0:c.zone_ado.add_(g)
        self.snapshot,self.random_state,self.anchor=self.capture()
        masked=self.digest(self.snapshot,omit_paths=self.paths)
        need(masked==self.base_mask,"no exported native changes outside ATP and Ado")
        return {"state":state,"root":self.root,"witness":self.source.witness,"start":int(self.core.moe_cortex.global_clock_tick),
                "anchor":self.anchor,"masked_sha":masked,"atp":self.value(c.zone_atp).tolist(),"ado":self.value(c.zone_ado).tolist()}

def main():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    raw={"schema":SCHEMA,"scope":SCOPE,"owners":[]}
    for seed in SEEDS:
        plant=MetabolicPlant(seed)
        try:
            src=plant.begin();row=collect(seed,src,plant.prepare,plant.run);raw["owners"].append(row)
            print(seed,"arms",sum(len(v) for v in row["arms"].values()),flush=True)
        finally:plant.core.close()
    a.out.write_text(json.dumps(raw,separators=(",",":"),allow_nan=False))
    result=verify(raw)
    a.out.with_name(a.out.stem+"-verified.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("verified",json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2),flush=True)
if __name__=="__main__":main()
