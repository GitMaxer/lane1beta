"""Stage133 audit native exact baseline, actual one-tick exposure and behavior."""
import json,sys,gzip
from collections import defaultdict,Counter
from statistics import median
from pathlib import Path
w=Path(sys.argv[1]);historic=Path(sys.argv[2])
def load(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return list(map(json.loads,f))
h=load(historic)
def k(z):return (z['stage'],z.get('label'),z.get('case'),z.get('wave'),z.get('mode'))
ref={k(z):z for z in h if z['stage']in ('free','stop','train','restore','summary')}
def remove_extra(z):
 if 'physical'not in z:return z
 rem={'input_sha','state_sha','ordinal','onset','h1_block'}
 def phys(x):
  if x['kind']!='pool':return x
  return {j:v if j!='before'else {a:b for a,b in v.items()if a not in rem} for j,v in x.items()if j!='pulse'}
 return dict(z,physical=[dict(p,physiology=[phys(x)for x in p['physiology']])for p in z['physical']])
def strip_digest(z):
 return dict(z,**{j:{a:b for a,b in z[j].items()if a!='digest'}for j in ('before','after','owner')if j in z})
def ph(z,pos):return next(p for p in z['physical']if p['pos']==pos)
def agg(z,mode):
 p=ph(z,1);pools=[x for x in p['physiology']if x['kind']=='pool'];frames=[x for x in p['physiology']if x['kind']=='frame']
 assert all(x['pulse']is None for q in z['physical']if q['pos']!=1 for x in q['physiology']if x['kind']=='pool')
 pulses=[x for x in pools if x['pulse']is not None]
 if mode=='baseline':assert not pulses
 else:
  assert all(x['pulse']['mechanism']==mode.split('_')[0] and x['pulse']['fraction']==.10 and x['before']['onset']and x['before']['ordinal']==(4 if mode.endswith('_late')else 1)for x in pulses)
  assert len({x['clock']for x in pulses})<=1 and len(pulses)<=2
  if pulses:assert len(pulses)==2
 assert bool(sum(x['final_zonal']for x in frames))==p['eventful']
 return {'case':z['case'],'pos1_eventful':p['eventful'],'pyr_total':sum(x['spikes']for x in pools),'pyr_peak':max(x['spikes']for x in pools),'margin_max':max(x['margin_max']for x in pools),'final_zonal':sum(x['final_zonal']for x in frames),'final_recurrent':sum(x['final_recurrent']for x in frames),'ticks':len(frames),'pulse_count':len(pulses),'pulses':pulses,'input_sha':p['actual_presented']['sha'],'query_sha':p['actual_query']['sha'],'prefix':p['prefix'],'feature_sha':p['feature']['sha'],'route':[(x['clock'],sorted(x['active']))for x in frames],'exact':z['row']['exact_eos']if z['stage']=='free'else z['actual_STOP']['eventful']and z['actual_STOP']['winner']==50256,'first_correct':z['row']['first_correct']if z['stage']=='free'else None,'free_eos':z['row']['learned_eos']if z['stage']=='free'else None,'winner':(z['row']['full_rank'][1].get('winner') if len(z['row']['full_rank'])>1 else None)if z['stage']=='free'else z['actual_STOP']['winner']}
out={'mechanisms':{}}
for mech in ('ahp','ado'):
 p=w/f'{mech}.jsonl'
 if not p.exists():p=w/f'{mech}.jsonl.gz'
 r=load(p)
 if not r or r[-1].get('status')!='complete':
  out['mechanisms'][mech]={'status':'incomplete','line_count':len(r),'last_stage':r[-1].get('stage')if r else None};continue
 assert 'exit 0'in (w/f'{mech}.guard').read_text()
 assert r[0]==h[0]
 baseline=[z for z in r if (z['stage']=='free'and z['label']in ('initial','after_training'))or(z['stage']=='stop'and z['mode']=='baseline')or z['stage']=='train'or(z['stage']=='restore'and z['label']in ('initial','after_training'))or z['stage']=='summary']
 counts=Counter();digest_diffs=[]
 for z in baseline:
  old=ref[k(z)]
  if z['stage']in ('train','summary'):
   assert strip_digest(z)==strip_digest(old)
   for field in ('before','after','owner'):
    if field in z and z[field]['digest']!=old[field]['digest']:digest_diffs.append([k(z),field,z[field]['digest'],old[field]['digest']])
  else:assert remove_extra(z)==old,(mech,k(z),'baseline drift')
  counts[z['stage']]+=1
 assert dict(counts)=={'free':40,'restore':2,'train':3,'stop':20,'summary':1}
 modes={'baseline':{},mech+'_late':{},mech+'_early':{}}
 for z in r:
  if z['stage']=='free'and z['label']!='initial':
   modes['baseline'if z['label']=='after_training'else z['label']]['free',z['case']]=z
  elif z['stage']=='stop':modes[z['mode']]['teacher',z['case']]=z
 assert all(len(v)==40 for v in modes.values())
 c={x['key']:x for x in r[0]['cases']}
 summary={'status':'complete','parity':counts,'historical_digest_diffs':digest_diffs,'free':sum(z['stage']=='free'for z in r),'teacher':sum(z['stage']=='stop'for z in r),'eval_ticks':sum(z['row']['physical_ticks']for z in r if z['stage']=='free')+sum(z['physical_ticks']for z in r if z['stage']=='stop'),'train_ticks':sum(z['ticks']for z in r if z['stage']=='train'),'updates':sum(z['updates']for z in r if z['stage']=='train'),'arms':{}}
 base=modes['baseline'];b={key:agg(z,'baseline')for key,z in base.items()}
 for mode,ys in modes.items():
  gs=defaultdict(list);rows={}
  for key,z in ys.items():
   kind,case=key;old=base[key];a=agg(z,mode);bb=b[key]
   assert ph(z,0)==ph(old,0),(mode,key,'first physiology drift')
   if kind=='free':assert z['actual_first']==old['actual_first']
   assert a['query_sha']==bb['query_sha']and a['input_sha']==bb['input_sha']and a['prefix']==bb['prefix'],(mode,key,'input/prefix drift')
   src={(p['clock'],p['zone']):p for p in ph(old,1)['physiology']if p['kind']=='pool'}
   a['pulse_baseline']=[]
   for p in a['pulses']:
    q=src[p['clock'],p['zone']]
    same_state=p['before']['state_sha']==q['before']['state_sha']
    same_input=p['before']['input_sha']==q['before']['input_sha']
    if not (same_state and same_input):
     # Different causal route/state before a pulse is a disqualifier,
     # retain the observed case but never claim isolated direct causal margin.
     pass
    a['pulse_baseline'].append({'zone':p['zone'],'clock':p['clock'],'same_state':same_state,'same_input':same_input,'baseline_margin':q['margin_max'],'actual_margin':p['margin_max'],'baseline_spikes':q['spikes'],'actual_spikes':p['spikes']})
   a['gained_event']=a['pos1_eventful']and not bb['pos1_eventful'];a['lost_event']=bb['pos1_eventful']and not a['pos1_eventful']
   a['gained_exact']=a['exact']and not bb['exact'];a['lost_exact']=bb['exact']and not a['exact']
   a['first_four_route_equal']=a['route'][:4]==bb['route'][:4]
   rows['/'.join(key)]=a
   groups=[(kind,c[case]['kind']),(kind,'all')]
   if c[case]['kind']=='joint':groups.append((kind,c[case]['split']+'_joint'))
   for gr in groups:gs[gr].append(a)
  def sum_group(v):
   p=[x for a in v for x in a['pulse_baseline']]
   return {'n':len(v),'eventful':sum(a['pos1_eventful']for a in v),'exact':sum(a['exact']for a in v),'gained_event':sum(a['gained_event']for a in v),'lost_event':sum(a['lost_event']for a in v),'gained_exact':sum(a['gained_exact']for a in v),'lost_exact':sum(a['lost_exact']for a in v),'exposed':sum(a['pulse_count']>0 for a in v),'pulse_cells':len(p),'pulse_state_input_exact':sum(x['same_state']and x['same_input']for x in p),'pulse_margin_shift_median':median(x['actual_margin']-x['baseline_margin']for x in p)if p else None,'pulse_spikes_total':sum(x['actual_spikes']for x in p),'first_four_route_equal':sum(a['first_four_route_equal']for a in v),'median_best_margin':median(a['margin_max']for a in v),'median_pyr_peak':median(a['pyr_peak']for a in v),'max_pyr_peak':max(a['pyr_peak']for a in v),'median_pyr_total':median(a['pyr_total']for a in v),'median_ticks':median(a['ticks']for a in v)}
  summary['arms'][mode]={'groups':{'/'.join(g):sum_group(v)for g,v in gs.items()},'rows':rows}
 out['mechanisms'][mech]=summary
print(json.dumps(out,indent=2,allow_nan=False))
