"""Actual paired recovery cap=0/1 on exact stock old acquisition; exposed seed diagnostic."""
import argparse,inspect,json,textwrap,linecache,traceback,hashlib,time
from pathlib import Path
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import CORPUS,MODES,fresh_base
from actual import probe
from ziwago.organism.trainer_handoff import runtime_source_sha256

def recovery_probe(cap):
 f=probe;s=textwrap.dedent(inspect.getsource(f))
 old="else:r=o.generate_response(source,max_tokens=max_tokens or max(2,len(targets)+2),query_preparation_mode='consistent')"
 assert s.count(old)==1;s=s.replace(old,"else:r=o.generate_response(source,max_tokens=max_tokens or max(2,len(targets)+2),query_preparation_mode='consistent',mesh_recovery_extra_windows=_recovery_cap)")
 old="features_sha=sha(l.last_features),state=state(c),evidence=evidence[-1],fresh=bool(l.last_spike_nonzero),vocab_size=len(ids)"
 assert s.count(old)==1;s=s.replace(old,"features_sha=sha(l.last_features),state=state(c),evidence=evidence[-1],fresh=bool(l.last_spike_nonzero),vocab_size=len(ids),recovery_dwell={k:v for k,v in (getattr(out,'dwell_telemetry',{}) or {}).items() if k in ('recovery_windows','recovery_extra_windows_used','recovery_total_ticks')}")
 old="finish=r.get('generation_finish_reason'),ticks=end-begin"
 assert s.count(old)==1;s=s.replace(old,"finish=r.get('generation_finish_reason'),mesh_recovery=r.get('mesh_recovery'),ticks=end-begin")
 ns=dict(f.__globals__,_recovery_cap=cap);name=f"<timing-actual-cap-{cap}>";linecache.cache[name]=(len(s),None,s.splitlines(True),name)
 exec(compile(s,name,'exec'),ns);return ns['probe']

def summarize_pair(x,y):
 assert x['source']==y['source'] and x['history']==y['history'] and x['targets']==y['targets']
 matched=[]
 for a,b in zip(x['rows'],y['rows']):
  if a['pos']!=b['pos'] or a['prefix']!=b['prefix']:break
  matched.append(dict(pos=a['pos'],prefix=a['prefix'],fresh0=a['fresh'],fresh1=b['fresh'],argmax0=a['argmax'],argmax1=b['argmax'],rank0=a['rank'],rank1=b['rank'],ticks0=a['after']-a['before'],ticks1=b['after']-b['before'],input_same=a['input']==b['input'],logits_same=a['logit_sha']==b['logit_sha'],dwell1=b['recovery_dwell']))
  # No use of cached stock later logits after divergent committed history.
  if a['pos']>=len(x['decisions']) or b['pos']>=len(y['decisions']) or x['decisions'][a['pos']]!=y['decisions'][b['pos']]:break
 recovered=[z for d in y['rows'] for z in [d.get('recovery_dwell',{}).get('recovery_windows',[])] if len(z)>1 and z[0].get('final_zonal_event') is False and any(w.get('final_zonal_event') for w in z[1:])]
 return dict(source=x['source'],history=x['history'],expected=x['targets'],decisions0=x['decisions'],decisions1=y['decisions'],complete0=x['complete'],complete1=y['complete'],finish0=x['finish'],finish1=y['finish'],ticks0=x['ticks'],ticks1=y['ticks'],recovery0=x['mesh_recovery'],recovery1=y['mesh_recovery'],actual_noevent_to_event_windows=recovered,matched_until_output_divergence=matched)

def run(a):
 o,c,base=fresh_base(a,a.seed,True,True)
 old=json.loads((a.pilot_raw/f'fresh_{a.seed}_stock.json').read_text())['result']['base']
 assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==old,"stock acquisition replay differs"
 pre=state(c);p0,p1=recovery_probe(0),recovery_probe(1);results=[]
 for ref in base['free']:
  group=[]
  for cap,p in ((0,p0),(1,p1)):
   q=p(o,c,ref['source'],ref['targets'],ref['history'],False,max_tokens=5)
   assert state(c)==pre,"timing policy failed exact native state rollback"
   q['cap']=cap;group.append(q)
  x,y=group;assert all(x[k]==ref[k] for k in ('decisions','complete','finish','ticks','expected_hex'))
  assert [z['logit_sha'] for z in x['rows']]==[z['logit_sha'] for z in ref['rows']]
  results.append(dict(pair=summarize_pair(x,y),raw=[x,y]))
 assert state(c)==pre
 return dict(seed=a.seed,source_digest=runtime_source_sha256(),acquisition_physical_ticks=base['physical_ticks'],acquisition_SLL=base['sll'],probe_physical_ticks=sum(q['ticks'] for r in results for q in r['raw']),post_acquisition_state=pre,original_cap0_qualified=all(x['complete'] for x in base['free']),pairs=results)

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--pilot-raw',type=Path,required=True);p.add_argument('--acquisition-raw',type=Path,required=True);p.add_argument('--seed',type=int,choices=(301,302),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.dir=a.dir.resolve();a.pilot_raw=a.pilot_raw.resolve()
 assert all((a.acquisition_raw/f'acquisition_{seed}_{mode}.json').exists() or (a.acquisition_raw/f'failed_{seed}_{mode}.txt').exists() for seed in (301,302) for mode in MODES),"acquisition diagnostic incomplete"
 start=time.monotonic()
 try:r=run(a)
 except Exception:
  (a.dir/f'failed_{a.seed}.txt').write_text(traceback.format_exc());raise
 doc=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),torch_version=torch.__version__,elapsed_seconds=time.monotonic()-start,result=r)
 f=a.dir/f'timing_{a.seed}.json';f.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('FINISHED',a.seed,'actual pairs',len(r['pairs']),'cap0/1 complete',[sum(z['pair'][f'complete{cap}'] for z in r['pairs']) for cap in (0,1)],'probe_ticks',r['probe_physical_ticks'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
