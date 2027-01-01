"""Independent read-only raw-score/physical substitution audit."""
import argparse,json,gc
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y443.state import paths,capture
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y482.run import ARMS,selected,measured

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.input.read_bytes();x=json.loads(raw);seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,_=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);assert x['status']=='complete' and x['fit']==fits
 out=dict(raw_sha=sha256(raw).hexdigest(),seed=seed,physical_ticks=0,score_rows=0,baselines=[],results=[])
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);pin=state_hash(core);assert x['D_rest_sha']==pin and x['D_rng_sha']==rng_pin() and x['D_clock']==list(clocks(core));del A,D,pair,cand;gc.collect(); baseline_phys=capture(core); baseline_hashes={p:data_sha256(v) for p,v in zip(baseline_phys.paths,baseline_phys.values)}
  def audit(v):
   case=v['case'];r=audit_read(v['read'],pin);r.update(raw_margins(v['read'],core,case));assert all(r[k]==vv for k,vv in v['margins'].items());out['physical_ticks']+=r['ticks'];out['score_rows']+=len(v['read']['rows']);return dict(id=case['id'],phase=case['phase'],**r)
  for v,c in zip(x['baselines'],fits,strict=True):assert v['case']==c;out['baselines'].append(audit(v))
  first=None
  for (n,mode),rr in zip(ARMS,x['results'],strict=True):
   assert (n,mode)==(rr['ticks'],rr['mode']);result=dict(ticks=n,mode=mode,reads=[],changed_temporal=set(),swapped_fields=set())
   for v,c in zip(rr['fit_reads'],fits,strict=True):
    assert v['case']==c;result['reads'].append(audit(v));f=v['physical'][0];r=f['swap'];assert len(v['physical'])==1 and f['physical_ticks']==n and f['start']==x['D_clock'] and f['end']==[z+n for z in f['start']] and r['clock']==f['end'] and r['exact'] and r['mode']==mode
    assert f['pre_phys_sha']==baseline_phys.digest;assert f['diagnostic_after_carrier']==f['diagnostic_after_swap'];assert f['diagnostic_before']==json.loads(json.dumps(measured(core)))
    for key in f['diagnostic_before']:
     p0=f['diagnostic_before'][key];p1=f['diagnostic_after_carrier'][key];
     for p2 in (p0,p1):
      v0=p2['value'];val=torch.from_numpy(unpack(v0)) if isinstance(v0,dict) else tuple(v0) if isinstance(v0,list) else v0;assert data_sha256(val)==p2['sha']
     if p0['sha']!=p1['sha']:result['changed_temporal'].add(key)
    exp=[p for p in paths(core) if selected(p,mode)]
    assert [z['path'] for z in r['selected']]==[list(p) for p in exp]
    for row in r['selected']:
     def val(k):return torch.from_numpy(unpack(row[k])) if isinstance(row[k],dict) else row[k]
     assert data_sha256(val('before'))==row['before_sha'] and data_sha256(val('source'))==row['source_sha']==row['after_sha'];
     assert row['source_sha']==(row['before_sha'] if mode=='current_placebo' else baseline_hashes[tuple(row['path'])])
     if row['source_sha']!=row['before_sha']:result['swapped_fields'].add('.'.join(map(str,row['path'])))
    if mode=='current_placebo':assert r['before']==r['after'] and not result['swapped_fields']
   old=sum(v['correct'] for v in result['reads'] if v['phase']=='A');new=sum(v['correct'] for v in result['reads'] if v['phase']=='B');admit=n==24 and mode not in ('stock','current_placebo') and old==new==2;assert (old,new,admit)==(rr['old_correct'],rr['new_correct'],rr['admitted']);
   if first is None and admit:first=[n,mode]
   result.update(old=old,new=new,admitted=admit,changed_temporal=sorted(result['changed_temporal']),swapped_fields=sorted(result['swapped_fields']));out['results'].append(result)
  assert first==x['selected'];out['selected']=first;a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
