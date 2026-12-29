"""Independent exact-source train-only Blue04 local counterfactual read/error probe."""
from __future__ import annotations
import argparse,base64,gzip,hashlib,json,math,resource,statistics,time
from pathlib import Path
import numpy as np
import torch
from interval_credit import direction_set,measure,require
FILES={'stock':'479fb2e7f7d6e4896fd9ce1c64231a62a89568534b3c46d314329d67a9fefaad','protected':'690c4f90007eeb1876f66e8dad445e5035412e9a3ef7778215387ea6cc341058','norm_sham':'88eb65b0a95e1383a7db51d3e6e154313ac0457e0a7d7a12c06f0699140040d9'}
VOCAB=50257;DIM=516;GAIN=.1;RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
def sha(x):return hashlib.sha256(x).hexdigest()
def file_sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for v in iter(lambda:f.read(1024**2),b''):h.update(v)
 return h.hexdigest()
def unpack_read(d):
 require(d['dtype']=='float32' and d['shape']==[DIM],'actual native read shape');b=base64.b64decode(d['b64'],validate=True)
 require(len(b)==DIM*4 and sha(b)==d['sha256'],'exact actual native read hash');a=np.frombuffer(b,dtype='<f4').copy();require(np.isfinite(a).all() and np.linalg.norm(a)>0.,'eventful native read values');return a
def unpack_scores(r):
 require(r['full_vocabulary_count']==VOCAB and r['native_linear_max_abs_error']==0.,'native linear score parity');b=base64.b64decode(r['score_f32_b64'],validate=True);require(len(b)==VOCAB*4 and sha(b)==r['score_f32_sha256'],'exact native full score hash');a=np.frombuffer(b,dtype='<f4').copy();require(np.isfinite(a).all() and int(np.argmax(a))==r['winner'],'actual native full winner');return a
def assert_source(case,decl,z):
 require(case['split']==decl['split']==z['split']=='train' and case['key']==decl['source_id']==z['key'] and decl['status']=='witnessed' and case['prompt']==decl['prompt'] and case['source_role']==decl['requested_role'],'current literal TRAIN source declaration')
 raw=case['prompt'].encode('utf-8');require(sha(raw)==decl['raw_sha256'],'exact current source bytes')
 occ=[o for o in decl['occurrences'] if o['role']==case['source_role']];require(len(occ)==1 and raw[occ[0]['start']:occ[0]['end']].decode('utf-8')==occ[0]['literal'],'actual requested literal role')
 sel=[e for e in z['scoped'] if e['stage']=='scoped_selected_row' and e['authority']];aps=[e for e in z['scoped'] if e['stage']=='scoped_apical' and e['row'] is not None]
 require(len(sel)==1 and sel[0]['source']==case['key'] and sel[0]['row'] in sel[0]['candidate_rows'] and bool(aps) and all(e['source']==case['key'] and e['row']==sel[0]['row'] and e['trace_status']=='unique'for e in aps),'actual source-sanctioned unique native trace')
 return dict(source=case['key'],raw_sha=decl['raw_sha256'],row=sel[0]['row'],role=case['source_role'],revision=decl['revision'],receipt_sha=sha(json.dumps([sel,aps],sort_keys=True,separators=(',',':'),allow_nan=False).encode()),sidecar=z['sidecar_after'],owner=z['owner_after'])
def observations(case,decl,z):
 source=assert_source(case,decl,z);reads=[e for e in z['events'] if e['stage']=='decoder_component'];rs=z['ranks'];require(len(reads)==len(rs),'native read/result chronology');out=[]
 expected=case['response_ids']+[50256];require(z['expected']==expected,'actual original train target chronology')
 for r,component in zip(rs,reads):
  p=r['position'];require(p in (0,1) and component['pos']==p and r['prefix']==component['prefix']==expected[:p] and r['target']==expected[p],'actual prefix position/target');require(r['eventful'],'native recorded eventful observation');x=unpack_read(component['read']);s=unpack_scores(r);t=int(r['target']);g=s.astype(np.float64);m=float(g[t]-max(g[:t].max(initial=-np.inf),g[t+1:].max(initial=-np.inf)));require(abs(m-r['margin'])<=1e-6,'actual recorded margin');require(p==0 or (z['actual']['decision_ids'][:1]==expected[:1] and r['winner']==50256 and z['actual']['learned_eos']),'STOP must be natural correct-prefix observation')
  out.append(dict(src=source,phase='ONSET'if p==0 else'STOP',target=t,x=x,scores=s,margin=m,read_sha=component['read']['sha256'],scores_sha=r['score_f32_sha256'],winner=r['winner']))
 return out

def load(path,mode):
 require(file_sha(path)==FILES[mode],'exact Blue04 archive SHA');start=None;end=None;aq=None;panels=[];live=[];authority=[];count=0
 with gzip.open(path,'rt')as f:
  for line in f:
   count+=1;r=json.loads(line);st=r['stage']
   if st=='start':start=r
   elif st=='A_qualified':aq=r
   elif st=='terminal':end=r
   elif st=='live_W':live.append(r)
   elif st=='authority_check' and ('train-' in r['key']):authority.append(r)
   elif st=='panel' and r['split']=='train' and r['tag'] in ('post-A','final-A','final-B'):panels.append(r)
 require(start and aq and end and end['status']=='COMPLETE' and start['seed']==3089 and start['source']==RUNTIME and start['credit_arm']==mode,'exact qualified archived experiment')
 d={x['source_id']:x for x in start['source_declaration'] if x['split']=='train'};c={x['key']:x for x in start['cases'] if x['split']=='train'};require(len(d)==len(c)==32 and len(panels)==48 and len(live)==192,'actual train source/receipt inventory')
 require(len(authority)==32 and len({r['key'] for r in authority})==32,'independent current train fact authority inventory');auth={r['key']:r for r in authority}
 obs={t:[] for t in ('post-A','final-A','final-B')};side={t:set() for t in obs}
 for z in panels:
  phase=z['tag'];owner=aq['owner'] if phase=='post-A' else end['final_owner'];require(z['owner_after']==owner,'same owner actual read restored');side[phase].add(z['sidecar_after']);rows=observations(c[z['key']],d[z['key']],z)
  if phase.startswith('final-'):
   ar=auth[z['key']];selected=rows[0]['src']['row'];require(ar['selected']==[selected] and selected in ar['eligible'] and bool(ar['apical']) and all(y['row']==selected and y['trace_status']=='unique'for y in ar['apical']),'independent current source row eligibility/trace receipt')
  obs[phase].extend(rows)
 require(all(len(s)==1 for s in side.values()) and side['final-A']==side['final-B'] and len(obs['post-A'])==32 and all(o['margin']>0 for o in obs['post-A']),'same acquired/terminal current source sidecar and A baseline')
 # Actual negative source receipts are not admitted by the new component.
 sample=panels[0];neg=[]
 try:assert_source(c[sample['key']],dict(d[sample['key']],status='revoked'),sample)
 except ValueError:neg.append('revoked_refused')
 try:assert_source(c[sample['key']],d[sample['key']],dict(sample,scoped=[]))
 except ValueError:neg.append('missing_authority_refused')
 try:assert_source(dict(c[sample['key']],source_role='wrong'),d[sample['key']],sample)
 except ValueError:neg.append('wrong_input_role_refused')
 # No claim of live authority: these are actual archived native read receipts.
 return obs,dict(mode=mode,seed=3089,archive_sha=FILES[mode],source=RUNTIME,raw_rows=count,A_owner=aq['owner'],terminal_owner=end['final_owner'],terminal_sidecar=next(iter(side['final-A'])),actual_A_exact=end['A_exact'],actual_B_exact=end['B_exact'],live_training_count=len(live),scored_training_count=sum(x['scored']for x in live),live_training_vectors_present=any('feature'in x or 'error_vector'in x for x in live),first_scored_training={k:v for k,v in next(x for x in live if x['scored']).items() if k in ('lesson_id','actual_input_sha','error_sha','gain','read_norm','error_norm','w_before')},negative=neg)

def aggregate(rs):
 names=tuple(rs[0]['arms']);out={}
 for arm in names:
  r=[x['arms'][arm]for x in rs];out[arm]=dict(n=len(r),mean_alignment=statistics.mean(x['alignment']for x in r),median_alignment=statistics.median(x['alignment']for x in r),mean_norm_ratio=statistics.mean(x['norm_ratio']for x in r),safe_updates=sum(x['floor_violations']==0 for x in r),total_floor_violations=sum(x['floor_violations']for x in r),mean_new_margin_gain=statistics.mean(x['new_margin_gain']for x in r),worst_floor_slack=min(x['min_floor_slack']for x in r))
 return out

def one(root,mode):
 obs,header=load(root/(mode+'.jsonl.gz'),mode);a=obs['post-A'];current=obs['final-A'];new=obs['final-B'];anchors={(r['src']['source'],r['phase']):r for r in a};require(len(anchors)==32,'unique A trained refs')
 X=np.stack([r['x']for r in current]);S=np.stack([r['scores']for r in current]);T=np.array([r['target']for r in current],np.int64);baseline=np.array([anchors[(r['src']['source'],r['phase'])]['margin']for r in current],np.float64);hist=np.stack([r['x']for r in a]);records=[]
 for row in new:
  scores=row['scores'];t=row['target'];e=-torch.softmax(torch.from_numpy(scores),0);e[t]+=1.;e=e.numpy().copy();x=row['x']
  dirs,receipt=direction_set(X,S,T,baseline,x,e,GAIN,hist)
  arms={k:measure(X,S,T,x,e,GAIN,y,receipt['floors'],receipt['positive'],scores,t)for k,y in dirs.items()}
  require(arms['slab_closest']['floor_violations']==arms['slab_null_compensated']['floor_violations']==0,'represented candidate old current margins')
  rec={k:v for k,v in receipt.items() if k not in ('floors','old_margins','positive','lower','upper','rival_extrema')};rec.update(lower=[float(q) if np.isfinite(q) else None for q in receipt['lower']],upper=[float(q)if np.isfinite(q)else None for q in receipt['upper']],extrema=receipt['rival_extrema'])
  records.append(dict(source=row['src'],phase=row['phase'],target=t,actual_winner=row['winner'],actual_read_sha=row['read_sha'],native_scores_sha=row['scores_sha'],counterfactual_error_sha=sha(e.tobytes()),actual_old_margin=row['margin'],gain=GAIN,geometry=rec,arms=arms))
 return dict(**header,old_source_anchors=len(a),observed_current_old=len(current),current_positive=sum(r['margin']>0 for r in current),current_nonpositive=sum(r['margin']<=0 for r in current),current_rows=[dict(source=r['src'],phase=r['phase'],target=r['target'],margin=r['margin'],anchor_margin=anchors[(r['src']['source'],r['phase'])]['margin'],read_sha=r['read_sha'],score_sha=r['scores_sha'])for r in current],new_read_count=len(new),summary={p:aggregate([x for x in records if p=='ALL'or x['phase']==p])for p in ('ALL','ONSET','STOP')if any(p=='ALL'or x['phase']==p for x in records)},records=records)
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);start=time.monotonic();r={m:one(a.results,m)for m in FILES};result=dict(kind='actual_train_only_same_terminal_owner_local_counterfactual',actual_training_updates=0,heldout_reads_used=0,gain=GAIN,current_floor='max(.9 current minimum, min(current minimum, .5 acquired A minimum))',arms=r,wall_seconds=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with a.out.open('x')as f:json.dump(result,f,sort_keys=True,allow_nan=False)
 for m,x in r.items():print(m,'current positive',x['current_positive'],'new obs',x['new_read_count'],{k:(round(v['mean_alignment'],4),v['safe_updates'],v['n'])for k,v in x['summary']['ALL'].items()})
 print('actual native writes=0, heldout reads used=0; wall/RSS',result['wall_seconds'],result['peak_rss'])
if __name__=='__main__':main()
