"""Independent exact reload, raw score and native Mesh/subset evidence audit."""
import argparse,json,gc
from pathlib import Path
from hashlib import sha256
import torch,numpy as np
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y443.state import paths,capture,_get
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y502.run import MODES,measured,MESH,THETA,FEEDBACK,RATIO,BIO,HIPPO,LAPLACE,CONCEPT,target_paths,coupled,laplace_pin,concept_pin

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.input.read_bytes();x=json.loads(raw);seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,_=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);assert x['status']=='complete' and x['fit']==fits
 out=dict(raw_sha=sha256(raw).hexdigest(),seed=seed,physical_ticks=0,rewound_physical_ticks=0,score_rows=0,baselines=[],results=[])
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);pin=state_hash(core);assert x['D_rest_sha']==pin and x['D_rng_sha']==rng_pin() and x['D_clock']==list(clocks(core));del A,D,pair,cand;gc.collect();base=capture(core);base_hashes={p:data_sha256(v) for p,v in zip(base.paths,base.values)};meshbase=data_sha256(_get(core,MESH));source_hashes={p:data_sha256(_get(core,p)) for p in HIPPO+BIO+THETA+FEEDBACK};ratio0=coupled(core);lap0=laplace_pin(core);con0=concept_pin(core);d0=json.loads(json.dumps(measured(core)))
  with core.evaluation_context(): eval_pin=state_hash(core)
  assert state_hash(core)==pin;out['evaluation_scope_pin']=eval_pin
  def audit(v):
   case=v['case'];r=audit_read(v['read'],pin);r.update(raw_margins(v['read'],core,case));assert all(r[k]==vv for k,vv in v['margins'].items());out['physical_ticks']+=r['ticks'];out['score_rows']+=len(v['read']['rows']);return dict(id=case['id'],phase=case['phase'],**r)
  for v,c in zip(x['baselines'],fits,strict=True):assert v['case']==c;out['baselines'].append(audit(v))
  first=None
  for mode,rr in zip(MODES,x['results'],strict=True):
   assert mode==rr['mode'];result=dict(mode=mode,reads=[],changed_temporal=set())
   for v,c in zip(rr['fit_reads'],fits,strict=True):
    assert v['case']==c;result['reads'].append(audit(v));f=v['physical'][0];assert f['pre_phys_sha']==base.digest and f['start']==x['D_clock'] and f['carrier_end']==[z+24 for z in f['start']] and f['physical_ticks']==24
    assert f['diagnostic_before']==d0;d1=f['diagnostic_after_carrier'];d2=f['diagnostic_after_swap']
    for key in d0:
     p0,p1=d0[key],d1[key]
     if p0['sha']!=p1['sha']:result['changed_temporal'].add(key)
     if isinstance(p1['value'],dict) and {'dtype','data','shape'}<=p1['value'].keys():assert data_sha256(torch.from_numpy(unpack(p1['value'])))==p1['sha']
    assert f['after']==f['carrier_end'] and f['coupled_before']==ratio0
    def lpin(ds):return lap0[0],data_sha256(torch.from_numpy(unpack(ds['.'.join(LAPLACE[0])]['value']).copy()))
    def cpin(ds):
     t,v=(torch.from_numpy(unpack(ds['.'.join(p)]['value']).copy()) for p in CONCEPT);g=core.life.hippo.episodic.w_semantic_graph;assert torch.equal(v,torch.maximum(t,.75*(g@t).clamp(0,1)).clamp(0,1));return con0[0],data_sha256((t,v))
    assert f['laplace']==[list(lpin(ds)) for ds in (d0,d1,d2)] and f['concept']==[list(cpin(ds)) for ds in (d0,d1,d2)]
    assert lpin(d2)==(lap0 if mode in ('laplace','hippo','all_narrow_hippo') else lpin(d1)) and cpin(d2)==(con0 if mode in ('concept','hippo','all_narrow_hippo') else cpin(d1))
    def ratio_at(ds):
     n,d,m=(torch.from_numpy(unpack(ds['.'.join(p)]['value']).copy()) for p in RATIO);assert (d>0).all();return data_sha256((n/d,n,d,m))
    assert f['coupled_after_carrier']==ratio_at(d1) and f['coupled_after_swap']==ratio_at(d2)==(ratio0 if mode=='all_narrow_hippo' else f['coupled_after_carrier'])
    changed={'.'.join(map(str,p)) for p in target_paths(mode) if mode!='current_placebo'}
    if mode=='all_narrow_hippo':changed.update({'.'.join(MESH),*('.'.join(map(str,p)) for p in BIO+THETA+FEEDBACK)})
    assert all(d1[k]==d2[k] for k in d1 if k not in changed) and all(d2[k]==d0[k] for k in changed)
    if mode=='stock':assert not f['swaps'] and d1==d2;continue
    r=f['swaps'][0];assert r['kind']=='hippo' and r['exact'] and r['clock']==f['after'] and [z['path'] for z in r['selected']]==[list(p) for p in target_paths(mode)]
    for row in r['selected']:
     p=tuple(row['path']);key='.'.join(map(str,p))
     def val(k):
      v=row[k]
      if not isinstance(v,dict):return v
      if {'dtype','data','shape'}<=v.keys():return torch.from_numpy(unpack(v).copy())
      return {int(i):torch.from_numpy(unpack(t).copy()) for i,t in v.items()}
     assert data_sha256(val('before_value'))==row['before_value_sha']==d1[key]['sha'] and data_sha256(val('source'))==row['source_sha']==row['after_value_sha']
     if mode=='current_placebo':assert row['source_sha']==row['before_value_sha']
     else:assert row['source_sha']==source_hashes[p]==d2[key]['sha']
    if mode=='current_placebo':assert r['before']==r['after'] and d1==d2
    if mode=='all_narrow_hippo':
     rb=f['swaps'][1];assert rb['kind']=='bio' and rb['before']==r['after'] and rb['clock']==r['clock'] and rb['rng']==r['rng'] and rb['exact'] and [z['path'] for z in rb['selected']]==[list(p) for p in BIO]
     for row in rb['selected']:
      p=tuple(row['path']);key='.'.join(map(str,p))
      def val(k):return torch.from_numpy(unpack(row[k]).copy()) if isinstance(row[k],dict) else row[k]
      assert data_sha256(val('before_value'))==row['before_value_sha']==d1[key]['sha'] and data_sha256(val('source'))==row['source_sha']==row['after_value_sha']==source_hashes[p]==d2[key]['sha']
     rt=f['swaps'][2];assert rt['kind']=='theta_feedback' and rt['before']==rb['after'] and rt['clock']==r['clock'] and rt['rng']==r['rng'] and rt['exact'] and [z['path'] for z in rt['selected']]==[list(p) for p in THETA+FEEDBACK]
     for row in rt['selected']:
      p=tuple(row['path']);key='.'.join(map(str,p))
      def val(k):
       v=row[k]
       if {'dtype','data','shape'}<=v.keys():return torch.from_numpy(unpack(v).copy())
       return {int(i):torch.from_numpy(unpack(t).copy()) for i,t in v.items()}
      assert data_sha256(val('before_value'))==row['before_value_sha']==d1[key]['sha'] and data_sha256(val('source'))==row['source_sha']==row['after_value_sha']==source_hashes[p]==d2[key]['sha']
     r1=f['swaps'][3];assert r1['kind']=='mesh' and r1['exact'] and r1['before']==rt['after'] and r1['clock']==r['clock'] and r1['rng']==r['rng'] and data_sha256(torch.from_numpy(unpack(r1['source']).copy()))==r1['source_sha']==r1['after_value_sha']==meshbase and data_sha256(torch.from_numpy(unpack(r1['before_value']).copy()))==r1['before_value_sha']==d1['.'.join(MESH)]['sha']
     r2=f['swaps'][4];assert r2['kind']=='instantaneous' and r2['before']==r1['after'] and r2['exact'] and r2['clock']==r['clock'] and r2['rng']==r['rng'] and [z['path'] for z in r2['selected']]==[list(p) for p in base.paths]
     for row in r2['selected']:
      def val(k):return torch.from_numpy(unpack(row[k]).copy()) if isinstance(row[k],dict) else row[k]
      assert data_sha256(val('before'))==row['before_sha'] and data_sha256(val('source'))==row['source_sha']==row['after_sha']==base_hashes[tuple(row['path'])]
   old=sum(v['correct'] for v in result['reads'] if v['phase']=='A');new=sum(v['correct'] for v in result['reads'] if v['phase']=='B');admit=mode in ('laplace','concept','hippo','all_narrow_hippo') and old==new==2;assert (old,new,admit)==(rr['old_correct'],rr['new_correct'],rr['admitted']);
   if first is None and admit:first=mode
   result.update(old=old,new=new,admitted=admit,changed_temporal=sorted(result['changed_temporal']));out['results'].append(result)
  assert first==x['selected'];out['selected']=first;
  assert all([v['scores_sha'] for v in aa['read']['rows']]==[v['scores_sha'] for v in bb['read']['rows']] for aa,bb in zip(x['results'][0]['fit_reads'],x['results'][-1]['fit_reads'],strict=True));out['placebo_scores_equal_stock']=True
  a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
