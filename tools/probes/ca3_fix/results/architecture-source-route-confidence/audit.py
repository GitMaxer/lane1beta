import gzip,json,sys,collections
from pathlib import Path
D=Path(sys.argv[1]);out={}
for name,seed in [('architecture-ach-type-wording-transport','2239'),('architecture-ach-type-wording-confirmation','2237')]:
 n=list(map(json.loads,gzip.open(D/name/f'{seed}-color-main.jsonl.gz','rt')))
 base={z['case']:z for z in n if z['stage']=='free'and z['label']=='after_training'};cross={z['case']:z for z in n if z['stage']=='free'and z['label']=='cross_full'}
 assert len(base)==len(cross)==32 and set(base)==set(cross)
 pred={}
 for k,b in base.items():
  c=cross[k];r=b['row']['full_rank'][0];s=c['row']['full_rank'][0];r_av=bool(r['eventful']);s_av=bool(s['eventful'])
  r_margin=float(r['top2_margin'])if r_av else None;s_margin=float(s['top2_margin'])if s_av else None
  if c['preps'][0]['transport']['view']==0: assert b['row']==c['row'];switch=False;con=False
  else:switch=(not r_av and s_av)or(r_av and s_av and s_margin>r_margin+1e-12);con=(not r_av and s_av)
  pred[k]={'pair':b['row']['pair'],'split':b['row']['split'],'stock':b['row']['exact_eos'],'full':c['row']['exact_eos'],'switch_av_margin':switch,'switch_access_only':con,'av_margin':c['row']['exact_eos']if switch else b['row']['exact_eos'],'access_only':c['row']['exact_eos']if con else b['row']['exact_eos'],'stock_margin':r_margin,'full_margin':s_margin,'stock_available':r_av,'full_available':s_av}
 groups=collections.defaultdict(list)
 for r in pred.values():groups[r['pair']].append(r)
 stats={m:{'exact':sum(r[m]for r in pred.values()),'both':sum(all(r[m]for r in g)for g in groups.values()),'heldout_both':sum(all(r[m]for r in g)for g in groups.values()if g[0]['split']=='heldout')}for m in ('stock','full','av_margin','access_only')}
 out[seed]={'stats':stats,'switch_counts':{m:sum(r[m]for r in pred.values())for m in ('switch_av_margin','switch_access_only')},'rows':pred,'scope':'detached selection of observed native candidate trajectories; no native output selector installed'}
print(json.dumps(out,indent=2))
