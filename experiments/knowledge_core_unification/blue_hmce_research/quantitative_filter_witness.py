#!/usr/bin/env python3
"""All exact V4 quantitative-only archival pairs: source filter path, no target IDs."""
from native_q_basis import *
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);p.add_argument('pair_receipts',type=Path);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 with gzip.open(a.receipts,'rt')as f:rows={r['source']['key']:r for r in map(json.loads,f)}
 with gzip.open(a.pair_receipts,'rt')as f:pp=[r for r in map(json.loads,f)if r['axis']=='quantitative'and r['view']=='pre_ca3_q']
 wanted={rows[r[k]]['archive_line']for r in pp for k in ('first','second')};physical={}
 with a.archive.open('rb')as f:
  for n,line in enumerate(f,1):
   if n not in wanted:continue
   x=json.loads(line);ev=x['events'];raw=next(e['vector']for e in ev if e['stage']=='raw_query');filt=next(e for e in ev if e['stage']=='primary_filter');stim=next(e for e in ev if e['stage']=='stimulus_vector'and e.get('caller',[None])[0]=='compute_clause_attractor_poles');q=next(e['q']for e in ev if e['stage']=='ca3_cleanup');physical[n]=dict(source_input_ids=filt['input'],source_selected_ids=filt['selected'],clause_stimulus_ids=stim['ids'],clause_stimulus=stim['vector'],actual_q=q,raw_q=raw,line_sha=sha(line))
 pairs=[]
 for r in pp:
  x,y=(rows[r[k]]for k in ('first','second'));ax,ay=(physical[z['archive_line']]for z in (x,y))
  for z,b in ((x,ax),(y,ay)):
   require(z['archive_line_sha']==b['line_sha']and z['pre_ca3_q']['sha256']==b['actual_q']['sha256']and z['raw_query']['sha256']==b['raw_q']['sha256'],'archive row/q exact');require(b['source_selected_ids']==b['clause_stimulus_ids'],'filter to clause actual')
  dx=float(np.linalg.norm(unit(tensor(ax['raw_q']))-unit(tensor(ay['raw_q']))));dy=float(np.linalg.norm(unit(tensor(ax['actual_q']))-unit(tensor(ay['actual_q']))))
  pairs.append(dict(split=r['split'],sources=(x['source'],y['source']),physical=(ax,ay),raw_unit_delta=dx,actual_unit_delta=dy,filter_selected_exact=ax['source_selected_ids']==ay['source_selected_ids'],actual_q_exact=ax['actual_q']['sha256']==ay['actual_q']['sha256'],raw_q_exact=ax['raw_q']['sha256']==ay['raw_q']['sha256']))
 a.out.write_text(to_json(dict(scope='exact quantitative-only native source token filter audit, no teacher',pairs=pairs))+'\n')
 print('pairs',len(pairs),'filter_selected_exact',sum(p['filter_selected_exact']for p in pairs),'actual_q_exact',sum(p['actual_q_exact']for p in pairs),'raw_q_exact',sum(p['raw_q_exact']for p in pairs))
if __name__=='__main__':main()
