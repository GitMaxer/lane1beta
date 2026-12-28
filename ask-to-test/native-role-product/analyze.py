"""Recompute native role-axis sign accuracy, free outputs and association scores."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{},'aggregate':{}}
tot=collections.defaultdict(collections.Counter);margins=collections.defaultdict(list);assocs=collections.defaultdict(list);role_margins=collections.defaultdict(list)
for seed in (173,191):
 ref=read(root.parent/'contrast-alignment'/f'seed{seed}.jsonl.gz');baseline=ref['baseline'];base={r['key']:r for r in baseline['rows']}
 er={}
 for mode in ('baseline','ordered','unsigned'):
  if mode=='baseline':
   d=ref;v=d['baseline'];st=d['start'];basis=None
  else:
   d=read(root/f'{mode}-seed{seed}.jsonl.gz');st=d['start']
   if d['summary']['status']!='completed':
    er[mode]={'incomplete':d['summary'],'support':d.get('support')};continue
   v=d['free'];basis=st['role_basis']
   assert d['support']['matched_available']==d['support']['selected']==st['native_selected_credit_count']
  assert v['exact_restore'] and v['nonW_exact']
  labels=st['labels'];eos=st['eos'];famlabels={'A':labels[:2],'B':labels[2:4]}
  e={'calibration':{k:st[k] for k in ('calibration_pairs','train_role_signs_correct','train_role_signs_total') if k in st},'support':d.get('support'),'test':{}}
  for split in ('train','heldout'):
   c=collections.Counter();g=collections.defaultdict(dict);ms=[];asc=[];rms=[]
   for r in v['rows']:
    if r['split']!=split:continue
    exact=r['committed_ids']==[r['target'],eos] and r['finish']=='learned_eos';assert exact==r['exact_eos']
    o=r['observations'][0];b=base[r['key']]
    c.update({'n':1,'exact':int(exact),'first':int(r['first_correct']),'first_eventful':int(o['event']),'no_mesh':int(r['finish']=='no_mesh_event'),'premature_EOS':int(r['committed_ids']==[eos]),'learned_EOS':int(r['finish']=='learned_eos'),'gains':int(exact and not b['exact_eos']),'losses':int(not exact and b['exact_eos'])})
    g[r['scene']][r['swap'],r['referent']]=r
    if o['event']:
     t=labels.index(r['target']);ms.append(float(o['scores'][t]-max(s for i,s in enumerate(o['scores']) if i!=t)))
     if basis is not None:
      f=np.array(o['feature']['values'][:64]);raw=(f-np.array(basis['center']['values']))@np.array(basis['axis']['values']);sign=1 if r['referent']==0 else -1
      rm=float(raw*st['orientation']*sign);rms.append(rm);c['role_sign_count']+=1;c['role_sign_correct']+=int(rm>0)
   for scene,b in g.items():
    rs=list(b.values());assert len(rs)==4;c['scenes']+=1;c['all4']+=all(r['exact_eos'] for r in rs);f=rs[0]['family']
    if all(r['observations'][0]['event'] for r in rs):
     l0,l1=map(labels.index,famlabels[f])
     def delta(s,q):
      score=b[s,q]['observations'][0]['scores'];return score[l0]-score[l1]
     z=[delta(0,0),-delta(0,1),-delta(1,0),delta(1,1)]
     asc.append(float(np.mean(z)));c['association_scenes']+=1;c['all4_positive_margin']+=all(i>0 for i in z)
   tot[mode,split].update(c);margins[mode,split].extend(ms);assocs[mode,split].extend(asc);role_margins[mode,split].extend(rms);e['test'][split]={'counts':dict(c),'median_target_margin':statistics.median(ms) if ms else None,'association_scene_mean_margins':asc,'median_role_sign_margin':statistics.median(rms) if rms else None}
  er[mode]=e
 out['seeds'][str(seed)]=er
for (a,s),v in tot.items():out['aggregate'].setdefault(a,{})[s]={'counts':dict(v),'median_target_margin':statistics.median(margins[a,s]) if margins[a,s] else None,'median_signed_association_contrast_margin':statistics.median(assocs[a,s]) if assocs[a,s] else None,'median_role_sign_margin':statistics.median(role_margins[a,s]) if role_margins[a,s] else None}
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['aggregate'],indent=2))
