"""Posthoc detached rewalk of actual fixed G13e readwindow raw, no new owner."""
import base64,collections,hashlib,json,statistics,struct,sys
from pathlib import Path
RAW_SHA='8e5c17c627202ed1e2a8d0e2cdb577a95d2f081b1458e1af40e482971c7da4e1'
def require(v,m):
 if not v:raise RuntimeError(m)
def phys(r):return [z for z in r['events']if z['stage']=='physical'and not z['prep']]
def spikes(z):
 t=z['spikes']; a=base64.b64decode(t['b64'],validate=True)
 require(hashlib.sha256(a).hexdigest()==t['sha256'] and t['dtype']=='float32' and len(a)==4*1024,'actual spike frame hash/shape')
 vals=[x for (x,)in struct.iter_unpack('<f',a)]
 require(all(x in (0.,1.)for x in vals),'observed spike bit vector')
 return sum(vals)
def run(path):
 h=hashlib.sha256();d=collections.defaultdict(dict); c=collections.Counter(); checkpoint=None; terminal=None
 for l in path.open('rb'):
  h.update(l);r=json.loads(l);c[r['stage']]+=1
  if r['stage']=='read_window_checkpoint':checkpoint=r
  if r['stage']=='terminal':terminal=r
  if r['stage']=='panel' and r.get('arm')=='ordered_natural': d['stock'][r['key']]=r
  if r['stage']=='panel' and 'window_policy'in r:
   require(r['key']not in d[r['window_policy']],'unique fixed source per arm')
   d[r['window_policy']][r['key']]=r
 require(h.hexdigest()==RAW_SHA,'exact finalized raw')
 require(terminal and terminal['status']=='READ_WINDOW_DIAGNOSTIC_COMPLETE' and not terminal['release_permitted'] and checkpoint['all_observed_receipts_exact'],'strict terminal and checkpoint')
 require(len(d)==5 and all(len(v)==24 and set(v)==set(d['stock'])for v in d.values()),'fixed full paired source panel')
 a,b=d['fixed_1plus1'],d['fixed_2plus0'];pair={}
 for i in (0,1):
  aa=[phys(a[k])[i]for k in a];bb=[phys(b[k])[i] for k in a]
  pair[str(i+1)]=dict(all_observed_fields_equal=sum(x==y for x,y in zip(aa,bb)),field_equal={k:sum(x[k]==y[k]for x,y in zip(aa,bb))for k in aa[0]},split_spike_counts=dict(collections.Counter(map(spikes,aa))),contiguous_spike_counts=dict(collections.Counter(map(spikes,bb))))
 views={}
 for name,v in d.items():
  values=list(v.values());ranks=[r['ranks'][0]for r in values if r['ranks'][0]['eventful']]
  offs={str(i+1):dict(physical_cases=sum(len(phys(r))>i for r in values),spike_bearing=sum(len(phys(r))>i and spikes(phys(r)[i])>0 for r in values))for i in range(max(len(phys(r))for r in values))}
  row=dict(n=24,exact=sum(r['exact']for r in values),first_eventful=len(ranks),first_immediate_eos=sum(r['actual']['immediate_eos']for r in values),physical_offsets=offs,whole_ticks=sum(r['actual']['physical_ticks']for r in values),first_ticks=sum(sum(z['actual_ticks']for z in r['receipts'][0]['windows'])for r in values),source_route=sum(r['read_route_proof']['qualified']for r in values))
  if ranks:
   m=[r['target_eos_margin']for r in ranks]
   row.update(first_target_rank_hist=dict(collections.Counter(r['rank']for r in ranks)),target_minus_eos_margin=dict(min=min(m),median=statistics.median(m),max=max(m)),actual_winner_hist=dict(collections.Counter(r['winner']for r in ranks)))
  views[name]=row
 c2=d['fixed_2plus2']; x2=d['fixed_2plus0']
 prefix_exact=sum(phys(c2[k])==phys(x2[k]) and c2[k]['ranks'][0]==x2[k]['ranks'][0]for k in x2)
 c4=d['fixed_4plus0']
 first_two_4_exact=sum(phys(c4[k])[:2]==phys(x2[k])for k in x2)
 return dict(scope='posthoc read-only paired actual raw rewalk, not new efficacy',raw_sha256=RAW_SHA,stage_counts=dict(c),checkpoint=checkpoint,views=views,physical_pair_split_vs_contiguous=pair,contiguous_two_vs_two_with_recovery_actual_physical_and_score_exact=prefix_exact,contiguous_four_first_two_physical_exact=first_two_4_exact,terminal_common_restore={k:terminal[k]for k in ('owner','W','tick','status','wall','release_permitted')})
if __name__=='__main__':
 require(len(sys.argv)==3,'raw and output')
 out=Path(sys.argv[2]); data=run(Path(sys.argv[1]));out.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
