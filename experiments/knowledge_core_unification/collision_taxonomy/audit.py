"""Reproducible collision audit: local actual byte receipts and public native hash excerpts.
Never treat missing observation as equality or compare unrelated owner/clock panels.
"""
import argparse,base64,csv,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
MODES=('stock','primary3','exact_all','sham')
PIN={'stock':'5d31657631a07d82ad809067f39e37f5e577076c7a56ffc473eb3400db4897cc','primary3':'9d517af976572f6f98403038911f451da63e4f434bb3d15c503f0135a2b57360','exact_all':'71a5da60139f851798218e5a8bb715a3f1bbf25a18f3f9304fc2d3cdbc73e5e5','sham':'88b143d32becf94977516b4c8aa17c3413ba69fe96db29a191abeed15ad82de0'}

def sha(x):return hashlib.sha256(x).hexdigest()
def pack(p):
 b=base64.b64decode(p['b64'],validate=True);assert sha(b)==p['sha256'];return p['sha256']
def score(r):
 b=base64.b64decode(r['score_f32_b64'],validate=True);assert len(b)==50257*4 and sha(b)==r['score_f32_sha256'];return r['score_f32_sha256']
def classify(distinct_source,stages):
 """First observed equality, not causal proof. Missing stages stay UNKNOWN."""
 if not distinct_source:return 'SAME_SOURCE_NOT_COLLISION'
 if stages.get('raw')=='equal':return 'SOURCE_CUE_ALIAS'
 if stages.get('raw')=='different'and stages.get('prepared')=='equal':return 'PREPARATION_ALIAS'
 if stages.get('prepared')=='different'and stages.get('selected')=='equal':return 'POLE_SELECTION_ALIAS'
 if stages.get('selected')=='different'and stages.get('read')=='equal':return 'PHYSICAL_READ_ALIAS'
 if stages.get('read')=='different'and stages.get('scores')=='equal':return 'DECODER_SCORE_ALIAS'
 if stages.get('scores')=='different':return 'DISTINCT_SCORES_NOT_LEARNING_PROOF'
 return 'UNKNOWN_EARLIEST_BOUNDARY'
def audit_native(path,mode):
 h=hashlib.sha256();cases={};panels={};writes=[];wave=[];n_scores=0
 with path.open('rb')as f:
  for line in f:
   h.update(line);x=json.loads(line);st=x['stage']
   if st=='start':cases={v['key']:v for v in x['cases']};source=x['source'];assert source=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
   elif st=='panel':
    first_rank=x['ranks'][0];assert first_rank['eventful'];sc=score(first_rank);n_scores+=1
    for r in x['ranks'][1:]:score(r);n_scores+=1
    events=x['events'];find=lambda st:next(v for v in events if v['stage']==st);raw=pack(find('raw_query')['vector']);prep=pack(find('preparation')['q']);sel=find('selected_query');q=pack(sel['q']);dec=next(v for v in events if v['stage']=='decoder_component'and v['pos']==0);read=pack(dec['read']);present=pack(dec['presented']);poles=[pack(e['pole'])for e in events if e['stage']=='ca3_cleanup'];panels[x['tag'],x['word'],x['split']]=dict(raw=raw,prepared=prep,selected=q,presented=present,read=read,scores=sc,indices=sel['indices'],ca3_cleanup=poles,exact=x['exact'],rank=first_rank['rank'],winner=first_rank['winner'],target=first_rank['target'])
   elif st=='ca3_write':
    pack(x['q']);pack(x['pole_after']);pack(x['sdr_after']);writes.append((x['key'],x['selected'],x['n_before'],x['n_after'],x['old_cosine']))
   elif st=='wave_source_summary':wave.append(x['trace_statuses'])
   elif st=='terminal':terminal=x
 assert h.hexdigest()==PIN[mode] and len(writes)==72
 def identity(k):return cases[k]['word'] # prereg case identity roster, never admission
 by=defaultdict(Counter)
 for k,row,nb,na,s in writes:by[row][identity(k)]+=1
 pairs=[]
 for tag in ('stock-initial','mode-initial','post-A'):
  for split in ('train','heldout'):
   if (tag,'fox',split)not in panels:continue
   a=panels[tag,'fox',split];b=panels[tag,'owl',split];st={k:'equal'if a[k]==b[k]else 'different'for k in ('raw','prepared','selected','presented','read','scores')};pairs.append(dict(tag=tag,split=split,stages=st,classification=classify(a['target']!=b['target'],st),shared_cleanup_row=bool(a['indices'] and a['indices']==b['indices'] and a['ca3_cleanup']==b['ca3_cleanup']),fox=a,owl=b))
 return dict(mode=mode,sha=h.hexdigest(),source=source,verified_score_vectors=n_scores,writes=len(writes),new=sum(na>nb for _,_,nb,na,_ in writes),row_identities={str(k):dict(v)for k,v in by.items()},trace_statuses=wave[-1],pairs=pairs,terminal={k:terminal[k]for k in ('status','strict_A8','per_word','train_exact','newly_correct_heldout')})
def audit_public_excerpt(path):
 x=json.loads(path.read_text());rows=x['rows'];groups={}
 if x['seed']==5961:
  return dict(seed=x['seed'],blob=x['blob'],path=x['path'],n=len(rows),source_distinct=len({r['source']for r in rows}),target_distinct=len({r['target']for r in rows}),prefill_distinct=len({r['prefill']for r in rows}),feature_distinct=len({r['feature']for r in rows}),winners=sorted({r['winner']for r in rows}))
 for r in rows:
  k=(r['kind'],r['mode']);groups.setdefault(k,[]).append(r)
 return dict(seed=x['seed'],blob=x['blob'],path=x['path'],source=x['source'],groups={'/'.join(k):dict(n=len(v),distinct={z:len({r[z]for r in v})for z in ('target','query','input','feature','logits')},correct=sum(r['winner']==r['target']for r in v),eventful=sum(r['eventful']for r in v),rollback=all(r['rollback']for r in v))for k,v in groups.items()})
def main():
 p=argparse.ArgumentParser();p.add_argument('native_dir',type=Path);p.add_argument('out',type=Path);a=p.parse_args();root=Path(__file__).parent;z=dict(native=[audit_native(a.native_dir/('A2917_'+m),m)for m in MODES],public=[audit_public_excerpt(p)for p in sorted(root.glob('public_*.json'))]);a.out.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
