"""Deep V37: actual synapse idle roundoff and native next-neuron comparator.
Natural matched controls first; then explicitly engineered common threshold shift
chosen using UNIT comparator only. Not a natural spike divergence rate.
"""
import argparse,json,random
import torch
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
def sha(x):return data_sha256(x.detach().cpu().contiguous())
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
def load(obj,state):
    load_runtime_tree(obj,state,_reuse_current_tensors=True,_remove_missing_attributes=True)
@torch.no_grad()
def run(seed,mode,steps):
    syn=GenesisSynapse(8,8,USSynapseCfg(density=.75,eta=.02),seed=seed);syn.externally_clocked=True
    syn.enable_het_syn=mode=="het"
    neuron=USNeuronPool(8,USNeuronCfg(stochastic=False,theta=-65.));neuron.reset_state(1)
    g=torch.Generator().manual_seed(seed*1009)
    for _ in range(5):
        pre=(torch.rand(1,8,generator=g)>.5).float();drive=syn.drive(pre);zero=torch.zeros_like(drive);out=neuron.step(drive,zero,zero)
        syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False);syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=0.,dt=0.)
    if mode=="floor":
        ij=syn.mask.nonzero()[0];syn.u_syn[ij[0],ij[1]]=.01
    before=export_runtime_tree(syn);nb=export_runtime_tree(neuron);anchor=data_sha256(before);na=data_sha256(nb)
    states={}
    for arm in ("unit","idle"):
        load(syn,before);load(neuron,nb)
        assert data_sha256(export_runtime_tree(syn))==anchor and data_sha256(export_runtime_tree(neuron))==na
        if arm=="unit":
            for _ in range(steps):syn.advance_time(1.,decay_weights=True,plasticity_enabled=True,spend_resource=False)
        else:syn.advance_idle(float(steps),decay_weights=True,plasticity_enabled=True,per_tick_ms=1.)
        states[arm]=export_runtime_tree(syn)
    state_shas={k:data_sha256(v)for k,v in states.items()}
    for pattern,pre in enumerate((torch.tensor([[1.,0.,1.,0.,0.,1.,0.,1.]]),torch.tensor([[0.,1.,0.,1.,1.,0.,1.,0.]]))):
        def step(arm,shift):
            load(syn,states[arm]);load(neuron,nb)
            assert data_sha256(export_runtime_tree(syn))==state_shas[arm] and data_sha256(export_runtime_tree(neuron))==na
            rf=neuron.refr.detach().clone();before_w=syn.w.detach().clone()
            drive=syn.drive(pre);zero=torch.zeros_like(drive);out=neuron.step(drive,zero,zero,vth_shift=shift,capture_refractory_dwell=True)
            v=out.v_s_pre_reset.detach().clone();th=out.theta_eff.detach().clone();s=out.s.detach().clone();error=out.error.detach().clone()
            # Actual output must equal hard comparator on this non-metabolic-gate source fixture.
            expected=((v>th)&(rf<=0)).float();assert torch.equal(expected,s)
            syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False)
            syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=.5,dt=0.)
            return {'drive':drive.tolist(),'v_pre':v.tolist(),'theta':th.tolist(),'refr':rf.tolist(),'spikes':s.tolist(),'error':error.tolist(),
                    'weights':syn.w.tolist(),'weight_delta_l2':float((syn.w-before_w).norm()),'post_owner_sha':data_sha256(export_runtime_tree(syn))}
        native={arm:step(arm,0.) for arm in states}
        emit({'stage':'natural','seed':seed,'mode':mode,'steps':steps,'pattern':pattern,'initial_synapse_sha':anchor,'initial_neuron_sha':na,
              'idle_state_shas':state_shas,'pre':pre.tolist(),'arms':native})
        # Select every eligible cell from unit comparator, not based on candidate result.
        u=native['unit']
        for j in range(8):
            if u['refr'][0][j]>0:
                emit({'stage':'refractory_skip','seed':seed,'mode':mode,'steps':steps,'pattern':pattern,'cell':j,'refr':u['refr'][0][j]});continue
            v=torch.tensor(u['v_pre'][0][j],dtype=torch.float32)
            ulp=float(torch.nextafter(v,torch.tensor(float('inf')))-v)
            base=float(u['theta'][0][j])-float(v)
            for offset in (-1,0,1):
                shift=base+offset*ulp
                out={arm:step(arm,shift)for arm in states}
                emit({'stage':'boundary','seed':seed,'mode':mode,'steps':steps,'pattern':pattern,'cell':j,'offset_ulp':offset,
                      'calibration_unit_v':float(v),'calibration_unit_theta':u['theta'][0][j],
                      'calibration_voltage_ulp':ulp,'common_shift':shift,'arms':out})
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1021,1031,1033]);a=p.parse_args()
    torch.set_num_threads(1)
    emit({'stage':'start','source_commit':'35602e8552232797deb49e5e745296b701dfec16','runtime_source_sha':runtime_source_sha256(),'seeds':a.seeds,'modes':['ordinary','floor','het'],'steps':[32,128],
        'calibration':'All nonrefractory unit cells, common native vth_shift=unit natural theta−pre-reset V ±1 FP32 voltage ULP; engineered boundary only.'})
    for seed in a.seeds:
        random.seed(seed);torch.manual_seed(seed)
        for mode in ('ordinary','floor','het'):
            for steps in (32,128):run(seed,mode,steps)
    emit({'stage':'summary','status':'completed'})
if __name__=='__main__':main()
