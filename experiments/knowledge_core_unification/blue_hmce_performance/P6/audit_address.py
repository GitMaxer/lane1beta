"""G2-style actual cleanup pole byte provenance vs Flat telemetry for native V7.
Also matched physical/read differences, no native owner and no causal inference.
"""
import argparse,base64,collections,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
import audit_v7 as a

def require(c,m):
 if not c:raise RuntimeError(m)
def verified(x):
 a.arr(x);return x['sha256']
def med(xs):return float(statistics.median(xs))if xs else None
def vals(xs):
 xs=[x for x in xs if x is not None];return dict(n=len(xs),median=med(xs),min=min(xs)if xs else None,max=max(xs)if xs else None)
def provenance_label(cleanup,query,telemetry):
 ix=sorted({x['index']for x in cleanup if x['index']>=0 and x['sha']==query})
 status='unique_match'if len(ix)==1 and telemetry in ix else 'unique_mismatch'if len(ix)==1 else 'ambiguous'if ix else 'no_actual_positive_cleanup'
 return ix,status
def phase_frames(r):
 fs=[a.p4.frame(e)for e in r['events']if e['stage']=='physical'];first=[f for f in fs if not f['prep']and f['position']==0];pre=[f for f in fs if f['prep']]
 return dict(prep=pre,first=first,all=fs)
def panel_record(r,reads):
 es=r['events'];cl=[e for e in es if e['stage']=='ca3_cleanup'];sel=a.one(es,'selected_query');g=a.one(r['geometry'],'hmce_selected');require(sel['indices']==g['indices'],'actual returned Flat telemetry match')
 cleanup=[dict(sha=verified(e['pole']),index=e['top_index'],no_match=e['no_match'])for e in cl]
 if reads:require(len(reads)==len(cleanup)and all(x['selected']==y['index']for x,y in zip(reads,cleanup)),'actual relation_read to cleanup row witness')
 post=g['post_transport'];evidence=[]
 for i,p in enumerate(sel['poles']):
  returned=verified(p);query=returned
  if post is not None:
   require(len(sel['poles'])==1 and verified(post['actual'])==returned,'actual transported pose witness, compare underlying stock base to cleanup');query=verified(post['base'])
  telemetry=sel['indices'][i]if i<len(sel['indices'])else None;ix,status=provenance_label(cleanup,query,telemetry)
  evidence.append(dict(provenance_sha=query,returned_sha=returned,matching_cleanup=ix,telemetry=telemetry,status=status,post_transport=post is not None))
 rs=[x for x in r['ranks']if x['position']==0];require(len(rs)==1,'first full score');rank=rs[0];score=a.score(rank)
 cs=[e for e in es if e['stage']=='decoder_component'and e['pos']==0];require(len(cs)==1,'actual first decoder read component');read=a.arr(cs[0]['read']);fs=phase_frames(r);first_receipt=[z for z in r['receipts']if z['position']==0][0];require([f['tick']for f in fs['first']]==first_receipt['physical_frame_ticks'],'actual first decoder frame join')
 return dict(key=r['key'],tag=r['tag'],category=r['category'],first_eventful=bool(rank['eventful']),first_winner=rank['winner']if rank['eventful']else None,full_exact=r['exact'],ticks=len(fs['all']),first_ticks=len(fs['first']),
             prep_spikes=sum(sum(f['spikes'])for f in fs['prep']),first_spikes=sum(sum(f['spikes'])for f in fs['first']),first_read_sha=cs[0]['read']['sha256'],first_read=read,first_score_sha=rank['score_f32_sha256'],first_score=score,
             returned_q_sha=sel['q']['sha256'],indices=sel['indices'],cleanup=cleanup,reads=reads,evidence=evidence,frames=fs)
def summarize_status(rs):
 out={};g=collections.defaultdict(list)
 for r in rs:
  status='|'.join(x['status']for x in r['evidence']);g[(r['tag'],r['category'])].append(r);g[(r['tag'],'all')].append(r);g[(r['tag'],'row_status='+status)].append(r)
 for (tag,cat),rows in g.items():
  c=collections.Counter(x['status']for r in rows for x in r['evidence']);out[tag+'/'+cat]=dict(n=len(rows),per_pole_counts=dict(c),unique_positive_n=sum(c[k]for k in ('unique_match','unique_mismatch')),first_eventful=sum(x['first_eventful']for x in rows),first_decoder_ticks=vals([x['first_ticks']for x in rows]),rollout_ticks=vals([x['ticks']for x in rows]),prep_spikes=vals([x['prep_spikes']for x in rows]),first_spikes=vals([x['first_spikes']for x in rows]),read_norm=vals([float(np.linalg.norm(x['first_read']))for x in rows]))
 return out
def pair(a0,b0):
 require(a0['key']==b0['key']and a0['tag']==b0['tag'],'matched source+phase');x=a0['first_read'];y=b0['first_read'];p=a0['first_score'];q=b0['first_score']
 ra={};
 for ph in ('prep','first'):
  A=a0['frames'][ph];B=b0['frames'][ph];pairs=list(zip(A,B));ra[ph]=dict(aligned=len(pairs),same_route=sum(set(v['active'])==set(w['active'])for v,w in pairs),left_only=max(0,len(A)-len(B)),right_only=max(0,len(B)-len(A)),gate_l1=vals([sum(abs(i-j)for i,j in zip(v['gate'],w['gate']))for v,w in pairs]))
 return dict(key=a0['key'],category=a0['category'],base_eventful=a0['first_eventful'],candidate_eventful=b0['first_eventful'],base_winner=a0['first_winner'],candidate_winner=b0['first_winner'],same_read=a0['first_read_sha']==b0['first_read_sha'],same_score=a0['first_score_sha']==b0['first_score_sha'],read_cos=a.cos(x,y),read_l2=float(np.linalg.norm(x-y)),score_l2=float(np.linalg.norm(p-q)),score_max=float(abs(p-q).max()),tick_delta=b0['ticks']-a0['ticks'],first_tick_delta=b0['first_ticks']-a0['first_ticks'],prep_spike_delta=b0['prep_spikes']-a0['prep_spikes'],first_spike_delta=b0['first_spikes']-a0['first_spikes'],routes=ra)
def audit(path,limit):
 complete=set();panels=collections.defaultdict(list);active=None;pending=None;prefix=None
 for r,info in a.prefix_read(path,limit):
  if r is None:prefix=info;break
  st=r['stage']
  if st=='hmce_begin':require(active is None and pending is None,'unjoined source in provenance stream');active=dict(arm=r['arm'],key=r['source'],reads=[])
  elif st=='relation_read':require(active is not None and r['arm']==active['arm'] and r['source']==active['key'],'actual source read scope');active['reads'].append(r)
  elif st=='hmce_selected':require(active is not None and r['source']==active['key'],'actual source selected scope');pending=active;active=None
  elif st in ('panel','train_query'):
   require(pending is not None and r['arm']==pending['arm']and r['key']==pending['key'],'actual completed source witness')
   if st=='panel':panels[r['arm']].append(panel_record(r,pending['reads']))
   pending=None
  elif st=='arm_restored':complete.add(r['arm'])
 rows={k:v for k,v in panels.items()if k in complete};out=dict(scope='exact actual positive cleanup pole bytes to selected Flat telemetry; post transport base comparison when present. Physical/presented/read correlations, no native cause claim.',raw_prefix=prefix,completed=sorted(complete),summary={m:summarize_status(v)for m,v in rows.items()},paired_stock={},rows={})
 for m,rs in rows.items():
  out['rows'][m]=[{k:v for k,v in x.items()if k not in ('first_read','first_score','frames')}for x in rs]
  if m=='stock'or 'stock'not in rows:continue
  left={(r['tag'],r['key']):r for r in rows['stock']};require(set(left)=={(r['tag'],r['key'])for r in rs},'actual same source cohort paired')
  pairs=collections.defaultdict(list)
  for x in rs:pairs[x['tag']].append(pair(left[x['tag'],x['key']],x))
  out['paired_stock'][m]={}
  for tag,ps in pairs.items():
   out['paired_stock'][m][tag]=dict(n=len(ps),same_read=sum(x['same_read']for x in ps),same_score=sum(x['same_score']for x in ps),lost_eventful=sum(x['base_eventful']and not x['candidate_eventful']for x in ps),gained_eventful=sum(not x['base_eventful']and x['candidate_eventful']for x in ps),all_rollout_tick_delta=sum(x['tick_delta']for x in ps),first_decoder_tick_delta=sum(x['first_tick_delta']for x in ps),metrics={k:vals([x[k]for x in ps])for k in ('read_cos','read_l2','score_l2','score_max','tick_delta','first_tick_delta','prep_spike_delta','first_spike_delta')},routes={ph:{k:sum(x['routes'][ph][k]for x in ps)for k in ('aligned','same_route','left_only','right_only')}for ph in ('prep','first')},rows=ps)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--prefix-bytes',type=int);p.add_argument('--out',type=Path,required=True);r=p.parse_args();d=audit(r.input,r.prefix_bytes);r.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print({k:v.get('post/all')for k,v in d['summary'].items()})
