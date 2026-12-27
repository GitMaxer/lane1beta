"""CPU local externally-clocked eligibility impulse controls, not G3.

The existing current-coincidence threshold is a declared policy, not a bug
fix. This only records the realised local response to a delayed third factor.
"""
import argparse,json,math
from pathlib import Path
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

def digest(s):return data_sha256(export_runtime_tree(s))

def study(seed):
    syn=GenesisSynapse(4,3,USSynapseCfg(density=1.),seed=seed,collect_telemetry=True)
    syn.externally_clocked=True
    pre=torch.tensor([[1.,0.,.5,0.]])
    error=torch.tensor([[1.,0.,0.]])
    post=torch.tensor([[1.,0.,0.]])
    zp=torch.zeros_like(pre);zq=torch.zeros_like(post)
    anchor=export_runtime_tree(syn);anchor_sha=digest(syn)
    syn.advance_time(1.,pre,post,decay_weights=False,plasticity_enabled=True)
    syn.learn(error,pre,post,.6,da_phasic=0.,ach=.5)
    primed=export_runtime_tree(syn);primed_sha=digest(syn);initial=syn.eligibility.clone()
    assert float(initial[0,0])>0.15 and initial.count_nonzero()==2
    rows=[]
    for delay in (1,10,100,1000):
        for threshold in (0.,.15):
            for fmod in (0.,.6):
                for da in (-.5,0.,.5):
                    load_runtime_tree(syn,primed,_remove_missing_attributes=True)
                    assert digest(syn)==primed_sha
                    syn.eligibility_threshold=threshold
                    syn.advance_time(float(delay),zp,zq,decay_weights=False,plasticity_enabled=True)
                    expected=initial.double()*math.exp(-delay/1000.)
                    error_linf=float((syn.eligibility.double()-expected).abs().max())
                    assert error_linf<1e-7
                    before_fast=syn.w_fast.clone();before_slow=syn.w_slow.clone();before_elig=syn.eligibility.clone()
                    syn.learn(zq,zp,zq,fmod,da_phasic=da,ach=.5)
                    fast=syn.w_fast-before_fast;slow=syn.w_slow-before_slow
                    combined=fast+slow
                    assert torch.equal(before_elig,syn.eligibility)
                    if threshold>0 or fmod==0 or da==0:assert combined.count_nonzero()==0
                    else:assert combined.count_nonzero()>0 and float(combined[0,0])*da>0
                    rows.append(dict(delay_ms=delay,threshold=threshold,f_mod=fmod,phasic_da=da,eligibility=float(before_elig[0,0]),eligibility_oracle_linf=error_linf,contact_delta=float(combined[0,0]),weight_delta_l2=float(combined.double().norm()),actual_updated_contacts=int(combined.count_nonzero()),state_sha=digest(syn)))
    load_runtime_tree(syn,anchor,_remove_missing_attributes=True);assert digest(syn)==anchor_sha
    return {'seed':seed,'anchor_sha':anchor_sha,'restored_sha':digest(syn),'primed_sha':primed_sha,'initial_eligibility':initial.tolist(),'arms':rows}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();torch.set_num_threads(1)
    report={'study':'externally-clocked local synapse, controlled synthetic events','seeds':[study(s) for s in (19,73)],'release_permitted':False,'native_organism_tick_count':0}
    Path(a.output).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
