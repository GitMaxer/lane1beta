"""Audit source-only physical cue provenance. Crossover is detached mesh input algebra."""
import sys,json,collections,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from ziwago.organism.trainer_handoff import data_sha256 as sha
torch.set_num_threads(1)
root=Path(sys.argv[1])
def load(p):return list(map(json.loads,p.read_text().splitlines()))
def mean(x):return statistics.mean(x)if x else None
names=['syntax_query','readout_context','episodic_context','tdr_context','apical_context']
def mix(src):
 v=[src['syntax_query']]+[src[k]for k in names[1:4]if float(src[k].norm())>0.]
 return F.normalize(torch.stack([F.normalize(x,p=2,dim=0)for x in v]).sum(0)+src['apical_context'],p=2,dim=0)
def vectors(x):return {k:torch.tensor(x['sources'][k]['values'],dtype=torch.float32)for k in names}
def geom(a,b):
 x=vectors(a);y=vectors(b);r=mix(x);s=mix(y)
 assert all(sha(x[k])==a['sources'][k]['sha'] and sha(y[k])==b['sources'][k]['sha']for k in names)
 base={'a_native_mix_qualified':a['qualified'],'b_native_mix_qualified':b['qualified'],'reconstructed_a':sha(r)==a['mesh_sha'],'reconstructed_b':sha(s)==b['mesh_sha']}
 if not all(base.values()):return base|{'status':'abstain_provenance'}
 dist=lambda z,w:float((z.double()-w.double()).norm())
 base|={'status':'qualified','mesh_equal':a['mesh_sha']==b['mesh_sha'],'transmitted_equal':a['transmitted_sha']==b['transmitted_sha'],'mesh_delta':dist(r,s),'transmitted_delta':dist(torch.tensor(a['transmitted']),torch.tensor(b['transmitted'])),'sources':{}}
 for k in names:
  q=mix(y|{k:x[k]});p=mix(x|{k:y[k]})
  base['sources'][k]={'equal':a['sources'][k]['sha']==b['sources'][k]['sha'],'delta':dist(x[k],y[k]),'old_norm':a['sources'][k]['norm'],'new_norm':b['sources'][k]['norm'],'replace_post_with_old_delta_to_old':dist(q,r),'replace_old_with_post_delta_to_post':dist(p,s)}
 return base
out={}
for tag in sys.argv[2:]:
 r=load(root/(tag+'-native.jsonl'));c=load(root/(tag+'-credit.jsonl'));end=r[-1];assert end['stage']=='summary' and end['status']=='complete' and 'exit 0'in(root/(tag+'.guard')).read_text()
 free=[v for v in r if v['stage']=='free'];train=[v for v in r if v['stage']=='train'];restore=[v for v in r if v['stage']=='restore'];assert all(v['exact']for v in restore)
 sr={(v['arm'],v['label'],v['case']):v for v in c if v['stage']=='cue_receipt'}
 cc=[v for v in c if v['stage']=='cue_receipt'];assert len(sr)==len(cc)==len(free)
 s={'summary':end,'free':len(free),'eval_ticks':sum(x['row']['physical_ticks']for x in free),'training_ticks':sum(x['ticks']for x in train),'updates':sum(y['updated']for x in train for y in x['credits']),'restores':len(restore),'cue_receipts':len(cc),'cue_native_mix_qualified':sum(v['qualified']for v in cc),'groups':{}}
 pre={v['case']:v for v in free if v['label']=='after_A360'and v['arm']=='control'};assert len(pre)==16
 for arm,lab in sorted({(x['arm'],x['label'])for x in free}):
  rows=[x for x in free if x['arm']==arm and x['label']==lab];assert len(rows)==16
  if lab=='initial':continue
  # all compared to original A360 context; for B360 ablations also compare to same-arm B360 default.
  q={'rows':[],'families':{}}
  for v in rows:
   case=v['case'];cur=sr[arm,lab,case];p=sr['control','after_A360',case]
   x={'case':case,'family':v['row']['family'],'exact':v['row']['exact_eos'],'available':v['row']['full_rank'][0]['eventful'],'decision_ids':v['row']['decision_ids'],'chosen_query_equal':pre[case]['row']['prep'][0]['chosen']['sha']==v['row']['prep'][0]['chosen']['sha'],'compared_to_A360':geom(p,cur)}
   if '_off' in lab or lab.endswith('-off'):
    base='after_B360'if lab.startswith('after_B360')else'after_A360';x['compared_to_default_same_dose']=geom(sr[arm,base,case],cur)
   q['rows'].append(x)
  for fam in ('A','B'):
   fs=[x for x in q['rows']if x['family']==fam];good=[x for x in fs if x['compared_to_A360']['status']=='qualified']
   lost=[x for x in good if not x['exact']and x['available']]
   q['families'][fam]={'exact':sum(x['exact']for x in fs),'available':sum(x['available']for x in fs),'per_color':{x['case'].rsplit('-',1)[-1]:sum(v['case'].endswith('-'+x['case'].rsplit('-',1)[-1])and v['exact']for v in fs)for x in fs},'heldout_exact':sum(x['exact']and '-heldout-'in x['case']for x in fs),'chosen_query_equal':sum(x['chosen_query_equal']for x in fs),'mix_equal':sum(x['compared_to_A360']['mesh_equal']for x in good),'source_qualified':len(good),'wrong_available_count':len(lost),'mesh_mean_delta':mean([x['compared_to_A360']['mesh_delta']for x in good]),'mean_source_delta':{k:mean([x['compared_to_A360']['sources'][k]['delta']for x in good])for k in names},'wrong_mean_delta_to_old_after_one_old_source':{k:mean([x['compared_to_A360']['sources'][k]['replace_post_with_old_delta_to_old']for x in lost])for k in names},'wrong_mean_total_delta':mean([x['compared_to_A360']['mesh_delta']for x in lost])}
  s['groups'][arm+'|'+lab]=q
 s['module_receipts']=[{'arm':v['arm'],'wave':v['wave'],'requested':v.get('requested_modules'),'actual':v.get('actual_modules'),'bank_changed':v['before']['bank']!=v['after']['bank'],'poles_before':v['before']['poles'],'poles_after':v['after']['poles'],'episodes_before':v['before']['episodes'],'episodes_after':v['after']['episodes']}for v in train]
 out[tag]=s
print(json.dumps(out,indent=2,allow_nan=False))
