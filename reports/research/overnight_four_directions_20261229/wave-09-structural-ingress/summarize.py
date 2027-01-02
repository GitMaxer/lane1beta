import json,sys,collections
from pathlib import Path
import numpy as np
def dist(a,b):return float(np.linalg.norm(np.asarray(a).flatten()-np.asarray(b).flatten()))
def cos(a,b):
 a=np.asarray(a).flatten();b=np.asarray(b).flatten();d=np.linalg.norm(a)*np.linalg.norm(b)
 return float(a@b/d) if d>1e-12 else None
def fresh(path):
 d=json.loads(path.read_text());rows=d['rows'];idx={(r['seed'],r['plain'],r['pair'],r['side'],r['arm']):r for r in rows};assert len(idx)==len(rows)
 keys=sorted({(r['seed'],r['pair']) for r in rows if not r['plain']});controls={(r['seed'],r['pair'],r['side']) for r in rows if r['plain']}
 out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],arms={},plain_controls=len(controls),plain_parity={})
 for arm in ('native','consistent','exact','layout'):
  p=[(idx[k[0],False,k[1],0,arm],idx[k[0],False,k[1],1,arm])for k in keys]
  ds=[dist(a['query']['q'],b['query']['q']) for a,b in p]
  n=sum(a['query']['after']-a['query']['before'] for a,b in p)
  out['arms'][arm]=dict(pairs=len(p),raw_equal=sum(a['query']['raw_sha']==b['query']['raw_sha'] for a,b in p),native_ids_equal=sum(a['receipt']['stock_ids']==b['receipt']['stock_ids'] for a,b in p),exact_ids_equal=sum(a['receipt']['ids']==b['receipt']['ids'] for a,b in p),query_equal=sum(a['query']['sha']==b['query']['sha'] for a,b in p),query_distance_mean=float(np.mean(ds)),query_distance_min=min(ds),query_distance_max=max(ds),prep_ticks=n,prep_exact={k:sum(x['sha'][k]==y['sha'][k] for a,b in p for x,y in zip(a['frames'][:a['query']['after']],b['frames'][:b['query']['after']])) for k in p[0][0]['frames'][0]['sha']},all_frames_equal=sum(a['frames']==b['frames'] for a,b in p),output_equal=sum(a['output']==b['output'] for a,b in p),runtime_outputs=collections.Counter(r['output']['finish'] for ab in p for r in ab if r['output'] is not None),notes=sum(bool(a['notes'])+bool(b['notes']) for a,b in p),layout_alt_parity=sum(bool(r['notes']) and r['notes'][0].get('same_bytes_alt_exact',False) for ab in p for r in ab))
 for arm in ('exact','layout'):
  p=[(idx[s,True,i,z,'consistent'],idx[s,True,i,z,arm]) for s,i,z in controls]
  out['plain_parity'][arm]=dict(query_equal=sum(a['query']==b['query'] for a,b in p),all_frames_equal=sum(a['frames']==b['frames'] for a,b in p))
 return out
def train(path):
 d=json.loads(path.read_text());runs=d['runs'];rall=sum([r['rows'] for r in runs],[]);out=dict(runs=len(runs),physical_ticks=d['physical_ticks'],attempts=len(rall),certified=sum(r['certified'] for r in rall),accepted=sum(r['stores'][0]['accepted'] for r in rall),tokens=sum(len(r['credits']) for r in rall),arms={})
 for arm in sorted({r['arm'] for r in runs}):
  rs=[r for r in runs if r['arm']==arm];rr=sum([x['rows'] for x in rs],[]);pa=[(a,b) for r in rs for a,b in zip(r['rows'][::2],r['rows'][1::2])] if not rs[0]['answers'] else []
  out['arms'][arm]=dict(attempts=len(rr),accepted=sum(r['stores'][0]['accepted'] for r in rr),target_exact=sum(bytes.fromhex(r['answer_observed_hex'])==b' '+bytes.fromhex(r['answer_hex']) for r in rr),stim_exact=sum(r['stimulus_ids']==r['source']['ids'] for r in rr),targets_changed=sum(r['targets']!=r['stock_targets'] for r in rr),notes=sum(bool(r['notes']) for r in rr),physical_ticks=sum(x['physical_ticks'] for x in rs),tokens=sum(len(r['credits']) for r in rr),contrast_pairs=len(pa),pair_keys_distinct=sum(a['stores'][0]['key_sha']!=b['stores'][0]['key_sha'] for a,b in pa),pair_query_distinct=sum(a['query']['resolved_sha']!=b['query']['resolved_sha'] for a,b in pa),pair_raw_distinct=sum(a['query']['input_sha']!=b['query']['input_sha'] for a,b in pa),pair_both_accepted=sum(a['stores'][0]['accepted'] and b['stores'][0]['accepted'] for a,b in pa),paired_literal={str(i):dict(keys_distinct=sum(a['stores'][0]['key_sha']!=b['stores'][0]['key_sha'] for a,b in pa if (a,b) in [tuple(r['rows'][2*i:2*i+2]) for r in rs]),query_distinct=sum(a['query']['resolved_sha']!=b['query']['resolved_sha'] for a,b in [tuple(r['rows'][2*i:2*i+2]) for r in rs]),acceptances=[[x['stores'][0]['accepted'] for x in r['rows'][2*i:2*i+2]] for r in rs]) for i in range(len(rs[0]['rows'])//2)} if pa else {})
 return out
def scale(path):
 d=json.loads(path.read_text());rows=d['rows'];idx={(r['seed'],r['pair'],r['length'],r['side'],r['arm']):r for r in rows}
 keys=sorted({(r['seed'],r['pair'],r['length']) for r in rows});out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],lengths={})
 for length in (0,16,64):
  ks=[k for k in keys if k[2]==length];group={}
  for arm in ('stock','exact','exact_byte','layout','layout_byte'):
   p=[(idx[*k,0,arm],idx[*k,1,arm]) for k in ks];ds=[dist(a['query'],b['query']) for a,b in p]
   g=dict(pairs=len(p),query_equal=sum(a['query_sha']==b['query_sha'] for a,b in p),mean_dist=float(np.mean(ds)),min_dist=min(ds),physical_equal={k:sum(x['sha'][k]==y['sha'][k] for a,b in p for x,y in zip(a['frames'],b['frames'])) for k in p[0][0]['frames'][0]['sha']})
   if arm.endswith('_byte'):
    base=arm.split('_')[0];ab=[(idx[*k,z,base],idx[*k,z,arm],idx[*k,1-z,base]) for k in ks for z in (0,1)]
    g['same_byte_query_exact']=sum(a['query_sha']==b['query_sha'] for a,b,_ in ab)
    g['same_byte_physical_exact']={key:sum(x['sha'][key]==y['sha'][key] for a,b,_ in ab for x,y in zip(a['frames'],b['frames'])) for key in p[0][0]['frames'][0]['sha']}
    rank={}
    for field in ('query','ec','dg','ca3','context'):
     def v(r):return r['query'] if field=='query' else r['frames'][0]['vectors'][field]
     margins=[cos(v(b),v(a))-cos(v(b),v(c)) for a,b,c in ab]
     rank[field]=dict(correct=sum(x>1e-8 for x in margins),total=len(margins),min_margin=min(margins))
    g['same_source_vs_contrast']=rank
   group[arm]=g
  out['lengths'][str(length)]=group
 return out
def detail(path):
 d=json.loads(path.read_text());rows=d['rows'];idx={(r['seed'],r['pair'],r['position'],r['side'],r['arm']):r for r in rows}
 keys=sorted({(r['seed'],r['pair'],r['position']) for r in rows});out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],positions={},all={})
 for arm in ('layout','detail','detail_byte'):
  for field in ('structural','lexical'):
   ks=[k for k in keys if (k[1]<4)==(field=='structural')]
   p=[(idx[*k,0,arm],idx[*k,1,arm]) for k in ks]
   distq=[dist(a['query'],b['query']) for a,b in p]
   out['all'][arm+':'+field]=dict(pairs=len(p),mean_distance=float(np.mean(distq)),min_distance=min(distq),query_equal=sum(a['query_sha']==b['query_sha'] for a,b in p),physical_equal={key:sum(x['sha'][key]==y['sha'][key] for a,b in p for x,y in zip(a['frames'],b['frames'])) for key in p[0][0]['frames'][0]['sha']})
   if arm=='detail_byte':
    ab=[(idx[*k,z,'detail'],idx[*k,z,'detail_byte'],idx[*k,1-z,'detail']) for k in ks for z in (0,1)]
    out['all'][arm+':'+field]['seg_exact']=sum(a['query_sha']==b['query_sha'] for a,b,_ in ab)
    out['all'][arm+':'+field]['same_byte_physical_exact']={key:sum(x['sha'][key]==y['sha'][key] for a,b,_ in ab for x,y in zip(a['frames'],b['frames'])) for key in p[0][0]['frames'][0]['sha']}
    rank={}
    for channel in ('query','ec','dg','ca3','context'):
     def v(r):return r['query'] if channel=='query' else r['frames'][0]['vectors'][channel]
     m=[cos(v(b),v(a))-cos(v(b),v(c)) for a,b,c in ab]
     rank[channel]=dict(correct=sum(x>1e-8 for x in m),total=len(m),min_margin=min(m))
    out['all'][arm+':'+field]['rank']=rank
  for pos in (0,16,32,64):
   ks=[k for k in keys if k[1]<4 and k[2]==pos];p=[(idx[*k,0,arm],idx[*k,1,arm]) for k in ks]
   out['positions'][arm+':'+str(pos)]=dict(pairs=len(p),mean_distance=float(np.mean([dist(a['query'],b['query']) for a,b in p])),physical_equal={key:sum(x['sha'][key]==y['sha'][key] for a,b in p for x,y in zip(a['frames'],b['frames'])) for key in p[0][0]['frames'][0]['sha']})
 return out
def recovery(path,prior):
 d=json.loads(path.read_text());rows=d['rows'];idx={(r['seed'],r['pair'],r['side'],r['arm']):r for r in rows}
 earlier={(r['seed'],r['pair'],r['side'],r['arm']):r for r in json.loads(prior.read_text())['rows'] if r['length']==64 and r['arm'] in ('layout','layout_byte')}
 matched=[(r,earlier[k]) for k,r in idx.items() if k in earlier]
 assert all(a['query_sha']==b['query_sha'] and a['frames']==b['frames'] for a,b in matched)
 out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],baseline_reproduced=len(matched),groups={})
 for group,seeds in (('original',(111,112)),('new',(115,116))):
  for arm in ('layout','detail'):
   pairs=[(idx[s,i,0,arm],idx[s,i,1,arm]) for s in seeds for i in range(4)]
   ab=[(idx[s,i,z,arm],idx[s,i,z,arm+'_byte'],idx[s,i,1-z,arm]) for s in seeds for i in range(4) for z in (0,1)]
   g=dict(pairs=len(pairs),mean_distance=float(np.mean([dist(a['query'],b['query']) for a,b in pairs])),query_equal=sum(a['query_sha']==b['query_sha'] for a,b in pairs),same_byte_query_exact=sum(a['query_sha']==b['query_sha'] for a,b,_ in ab),physical_equal={key:sum(x['sha'][key]==y['sha'][key] for a,b in pairs for x,y in zip(a['frames'],b['frames'])) for key in pairs[0][0]['frames'][0]['sha']})
   rank={}
   for ch in ('query','ec','dg','ca3','context'):
    def v(r):return r['query'] if ch=='query' else r['frames'][0]['vectors'][ch]
    m=[cos(v(b),v(a))-cos(v(b),v(c)) for a,b,c in ab]
    rank[ch]=dict(correct=sum(x>1e-8 for x in m),total=len(m),min_margin=min(m))
   g['rank']=rank;out['groups'][group+':'+arm]=g
 return out
if __name__=='__main__':
 p=Path(sys.argv[1]);out={'fresh':fresh(p/'receipt.json')}
 for name,fn in (('public',fresh),('trainer',train),('answer',train),('scale',scale),('detail',detail)):
  f=p/(name+'_receipt.json')
  if f.exists():out[name]=fn(f)
 if (p/'recovery_receipt.json').is_file():out['recovery']=recovery(p/'recovery_receipt.json',p/'scale_receipt.json')
 out['total_physical_ticks']=sum(x['physical_ticks'] for x in out.values())
 (p/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(json.dumps(out,indent=2,ensure_ascii=False))
