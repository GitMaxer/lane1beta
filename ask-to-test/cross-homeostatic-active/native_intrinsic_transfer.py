"""Actual USNeuronPool dose-matched pulse vs continuous transfer and native local AHP/metabolic factorial.
No recurrent synapses, no source changes or claim of ISN. Diagnostic energy ownership and native AHP arguments only.
"""
import argparse,json,math,random
import numpy as np
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
def emit(r):print(json.dumps(r,allow_nan=False),flush=True)
@torch.no_grad()
def run(seed,n,target,level,form,block_ahp,external_energy,tape):
 p=USNeuronPool(n,USNeuronCfg(stochastic=False,target_spike_rate=target));p.reset_state(1)
 p.external_energy=external_energy
 assert not p.enable_elif_metabolic_gate and p.energy.eq(1).all() and p.ado_i.eq(0).all()
 z=torch.zeros((1,n));rows=[];T=len(tape);continuous=tape.double().mean(0).float()
 drive=tape if form=='pulse' else continuous.expand_as(tape)
 assert torch.allclose(drive.double().sum(0),tape.double().sum(0),rtol=1e-7,atol=1e-6)
 summary={'spikes':0,'raw_supra':0,'refractory_blocked':0,'ca':0.,'energy':0.,'ahp':0.,'margin':0.,'theta':0.,'theta_base':0.,'v_d':0.}
 first=None
 for t in range(T):
  o=p.step(drive[t][None],z,z,ahp_block=1.0 if block_ahp else None,capture_refractory_dwell=True)
  d=o.refractory_dwell_summary;assert d['valid'] and not d['metabolic_gate_enabled']
  s=int(o.s.sum());assert d['emitted_supra_count']==s
  if first is None and s:first=t
  summary['spikes']+=s;summary['raw_supra']+=d['supra_count'];summary['refractory_blocked']+=d['refractory_blocked_supra_count']
  for k,v in {'ca':d['ca_after_mean'],'energy':d['atp_after_mean'],'ahp':d['ahp_conductance_used_mean'],
              'margin':float((o.v_s_pre_reset-o.theta_eff).mean()),'theta':float(o.theta_eff.mean()),'theta_base':float(p.theta_base.mean()),'v_d':float(o.v_d.mean())}.items():summary[k]+=v
  if (t+1)%100==0 or t+1==T:
   count=t+1-(rows[-1]['end_tick']if rows else 0)
   rows.append({'end_tick':t+1,'ticks':count,'actual_spikes':summary['spikes'],'rate':summary['spikes']/(count*n),
     'raw_supra':summary['raw_supra'],'refractory_blocked':summary['refractory_blocked'],
     **{k:summary[k]/count for k in ('ca','energy','ahp','margin','theta','theta_base','v_d')}})
   summary={k:0 if k in ('spikes','raw_supra','refractory_blocked')else 0. for k in summary}
 assert sum(r['ticks']for r in rows)==T
 if external_energy:assert p.energy.eq(1).all()
 if block_ahp:assert all(r['ahp']==0. for r in rows)
 return {'stage':'trial','seed':seed,'n':n,'target':target,'level':level,'form':form,'block_ahp':block_ahp,'external_energy':external_energy,
 'actual_ticks':T,'first_spike_tick':first,'pulse_sha':data_sha256(tape),'actual_drive_sha':data_sha256(drive.contiguous()),
 'actual_input_dose':drive.double().sum(0).tolist(),'actual_predeclared_pulse_dose':tape.double().sum(0).tolist(),'rows':rows,
 'final_energy':p.energy.tolist(),'final_theta':p.theta.tolist(),'final_theta_base':p.theta_base.tolist()}
def main():
 a=argparse.ArgumentParser();a.add_argument('--seeds',type=int,nargs='+',default=[1567,1571]);a.add_argument('--ticks',type=int,default=1500);p=a.parse_args()
 assert p.ticks%100==0 and p.ticks>=1000
 torch.set_num_threads(1)
 emit({'stage':'start','source_commit':'3d78de9','runtime_source_sha':runtime_source_sha256(),'seeds':p.seeds,'ticks_per_trial':p.ticks,'levels':[1.,4.],'pulses':'p=.2 same seed per n across blocked arms; sustained per-cell exact mean of predeclared pulse tape',
 'scope':'native standalone pool only, same supplied AMPA dose, no source config changes; external_energy fixed at initial unit ATP and source ahp_block=1 are explicit diagnostic treatments; no default bypass or ISN claim'})
 for seed in p.seeds:
  for n,target in [(24,.03),(8,.05)]:
   rand=torch.rand((p.ticks,n),generator=torch.Generator().manual_seed(seed+n))
   mask=(rand<.2).float()
   for level in (1.,4.):
    tape=mask*level
    for form in ('pulse','sustained'):
     for block in (False,True):
      for ext in (False,True):emit(run(seed,n,target,level,form,block,ext,tape))
 emit({'stage':'summary','status':'complete'})
if __name__=='__main__':main()
