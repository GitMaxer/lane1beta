#!/usr/bin/env python3
"""Exploratory actual homonym/ref-only archive audit; no answer or fitting."""
from native_q_basis import *
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);p.add_argument('archive',type=Path);p.add_argument('--dataset',default='G2');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 with gzip.open(a.receipts,'rt')as f:rows=[json.loads(l)for l in f if True]
 co=defaultdict(list)
 for r in rows:
  if r['dataset']==a.dataset and r['source']['schema']=='v4':
   co[(r['tag'],r['owner'],r['source']['phase'],r['source']['split'])].append(r)
 pp=[];inventory=[]
 for k,z in sorted(co.items()):
  candidates=[]
  for i,x in enumerate(z):
   F=x['source']['factors']
   for y in z[i+1:]:
    G=y['source']['factors']
    if set(F)!=set(G)or [u for u in F if F[u]!=G[u]]!=['identity_set']:continue
    u,v=sorted((x,y),key=lambda r:r['source']['key']);candidates.append((u,v))
  used=set();selected=[]
  for u,v in sorted(candidates,key=lambda x:(x[0]['source']['key'],x[1]['source']['key'])):
   ids=(u['source']['key'],v['source']['key'])
   if any(x in used for x in ids):continue
   used.update(ids);selected.append((u,v));pp.append((k,u,v))
  inventory.append(dict(tag=k[0],phase=k[2],split=k[3],source_rows=len(z),identity_ref_only_candidates=len(candidates),disjoint_pairs=len(selected)))
 need={(r['tag'],r['archive_line'])for k,x,y in pp for r in (x,y)}
 physical={}
 with a.archive.open('rb')as f:
  for n,line in enumerate(f,1):
   if not any(k[1]==n for k in need):continue
   x=json.loads(line);ev=x['events'];raw=next(e['vector']for e in ev if e['stage']=='raw_query');filt=next(e for e in ev if e['stage']=='primary_filter');stim=next(e for e in ev if e['stage']=='stimulus_vector'and e.get('caller',[None])[0]=='compute_clause_attractor_poles');q=next(e['q']for e in ev if e['stage']=='ca3_cleanup');physical[(x['tag'],n)]=dict(source_input_ids=filt['input'],source_selected_ids=filt['selected'],clause_stimulus_ids=stim['ids'],clause_stimulus=stim['vector'],actual_q=q,raw_q=raw,line_sha=sha(line))
 pairs_out=[]
 for k,x,y in pp:
  ax=physical[(x['tag'],x['archive_line'])];ay=physical[(y['tag'],y['archive_line'])]
  for r,b in ((x,ax),(y,ay)):
   require(r['archive_line_sha']==b['line_sha']and r['pre_ca3_q']['sha256']==b['actual_q']['sha256']and r['raw_query']['sha256']==b['raw_q']['sha256'],'archive row/q exact');require(b['source_selected_ids']==b['clause_stimulus_ids'],'filter to clause actual')
  dx=float(np.linalg.norm(unit(tensor(ax['raw_q']))-unit(tensor(ay['raw_q']))));dy=float(np.linalg.norm(unit(tensor(ax['actual_q']))-unit(tensor(ay['actual_q']))))
  pairs_out.append(dict(tag=k[0],phase=k[2],split=k[3],sources=(x['source'],y['source']),physical=(ax,ay),raw_unit_delta=dx,actual_unit_delta=dy,filter_selected_exact=ax['source_selected_ids']==ay['source_selected_ids'],actual_q_exact=ax['actual_q']['sha256']==ay['actual_q']['sha256'],raw_q_exact=ax['raw_q']['sha256']==ay['raw_q']['sha256']))
 a.out.write_text(to_json(dict(scope='exploratory exact ref-only source contrasts; source token IDs only, no teacher',inventory=inventory,pairs=pairs_out))+'\n')
 print('pairs',len(pairs_out),'filter_selected_exact',sum(p['filter_selected_exact']for p in pairs_out),'actual_q_exact',sum(p['actual_q_exact']for p in pairs_out),'raw_q_exact',sum(p['raw_q_exact']for p in pairs_out))
 for p in pairs_out:print(p['tag'],p['split'],p['raw_unit_delta'],p['actual_unit_delta'],p['filter_selected_exact'])
if __name__=='__main__':main()
