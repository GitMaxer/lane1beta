#!/usr/bin/env python3
"""Independent exact typed V23 field export rewalk; no accepted timestamp allowance.
The original strict raw failure is preserved even if all actual leaves eventually
prove to be observed_at. No native owner, state mutation or normalization.
"""
from __future__ import annotations
import argparse,collections,datetime,gzip,hashlib,json,sys
from pathlib import Path
PERF=Path(__file__).resolve().parents[1]/'blue_hmce_performance';sys.path[:0]=[str(PERF/'P10'),str(PERF/'P25')]
import stream_fields as sf
import audit_v23_raw_independent as physical
import localize_v23_parity_difference as strict_diff
PINS={'stream_fields.py':'62048acb9f25f95e90e6928d3687d455ed63362685ee159dacd1fec7043517e9'}
PRIOR_SHA='801d1b4f0aa442cd02e58d21fdfab466f1b3d12053e83141b9f83e1268e050e8'

def req(c,m):sf.req(c,m)
def file_sha(path):return sf.file_sha(path)
def record_path(p):
 return len(p)==4 and p[:2]==[['str','core'],['str','language_memory_records']] and p[2][0]=='index'and p[3][0]=='str'and p[3][1]in ('observed_at','pair_id','prompt','response')
def typed_stream(path,index,stats,records):
 # allowed=empty is critical: all actual leaf differences retained/compared.
 for k,r in sf.stream_fingerprint(path,index,stats,allowed=()):
  p=json.loads(k)
  if record_path(p):records.setdefault(int(p[2][1]),{})[p[3][1]]=r
  yield k,r

def clean_stats(x):
 return {k:({n:{a:b for a,b in q.items()if a!='normalized_merkle'}for n,q in v.items()}if k=='top_level' else v)for k,v in x.items()if k not in ('normalized_field_merkle','timestamps')}
def compare_fields(folder,old,new,diff_path):
 sa={};sb={};ra={};rb={};aa=typed_stream(folder/old['file'],old,sa,ra);bb=typed_stream(folder/new['file'],new,sb,rb);a=next(aa,None);b=next(bb,None);counts=collections.Counter();paths=collections.Counter();h=hashlib.sha256();nbytes=0;examples=[];time_rows=[]
 with diff_path.open('xb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=6)as g:
  while a is not None or b is not None:
   if b is None or (a is not None and a[0]<b[0]):k,x=a;y=None;a=next(aa,None)
   elif a is None or b[0]<a[0]:k,y=b;x=None;b=next(bb,None)
   else:k,x=a;_,y=b;a=next(aa,None);b=next(bb,None)
   if x==y:continue
   p=json.loads(k);container=x is not None and y is not None and x['kind']in ('dict','list','tuple')and y['kind']==x['kind']and x.get('n')==y.get('n');kind='changed_container_ancestor'if container else 'raw_leaf_or_shape_difference';counts[kind]+=1
   row=dict(path=sf.display(p),typed_path=p,a=x,b=y,classification=kind);z=sf.canon(row)+b'\n';h.update(z);nbytes+=len(z);g.write(z)
   if not container:
    paths[p[-1][1]if p else '<root>']+=1
    if len(examples)<128:examples.append(row)
    if record_path(p)and p[-1][1]=='observed_at':time_rows.append(row)
 req(sa['raw_owner']==old['raw_owner']and sb['raw_owner']==new['raw_owner'],'exact native raw owner joins to independently rewalked typed complete fields');return dict(old=clean_stats(sa),kernel_v23=clean_stats(sb),raw_difference_counts=dict(counts),changed_leaf_final_tokens=dict(paths),raw_leaf_examples=examples,observed_at_candidate_rows=time_rows,record_fields={'old':ra,'kernel_v23':rb},all_diff_archive=dict(file=diff_path.name,raw_sha=h.hexdigest(),raw_bytes=nbytes,gzip_sha=file_sha(diff_path),gzip_bytes=diff_path.stat().st_size),raw_strict_parity=bool(sa['raw_owner']==sb['raw_owner'] and not counts),raw_strict_parity_waived=False)

def raw_index(path):
 fields={};credits=collections.defaultdict(list);start=terminal=None;post=set();trained=set();n=0;h=hashlib.sha256();groups=set()
 with path.open('rb') as f:
  for l in f:
   req(l.endswith(b'\n'),'complete actual field diagnostic raw boundary');h.update(l);n+=1;r=json.loads(l);st=r['stage'];impl=r.get('implementation')
   if st=='start':start=r;req(start['mode_subset']==['source_cue']if 'mode_subset'in start else start['modes']==['source_cue'],'only exposed source_cue diagnostic');req(start['field_driver_pin']['strict_comparator_unchanged']is True and start['field_driver_pin']['raw_strict_parity_waived']is False,'strict comparator retained')
   if st=='typed_owner_fields':
    req(r['mode']=='source_cue'and impl in ('old','kernel_v23')and impl not in fields and impl in trained and impl not in post,'exact posttraining before any post-read field witness');req(type(r['read_only_exact'])is bool and r['read_only_exact']==(r['stamp_before']==r['stamp_after']) and r['stamp_before']['clock']==80 and r['field_index']['raw_owner']==r['stamp_before']['owner'] and r['raw_strict_parity_waived']is False,'actual raw owner/stamp witness including explicit failure');fields[impl]=r
   elif st=='nested':
    z=r['receipt'];groups.add(impl)
    if z['stage']=='native_pair_credit':credits[impl].append(z['pair_id'])
    if z['stage']=='training':trained.add(impl)
   elif st=='parity_panel'and r['tag']=='post':
    post.add(impl);req(impl in fields and fields[impl]['read_only_exact'] and r['owner_after']==fields[impl]['stamp_after'],'actual every post-read owner matches exported same trained owner')
   elif st=='terminal':terminal=r
 req(start is not None and terminal is not None,'actual terminal raw required for field localization');return dict(start=start,terminal=terminal,fields=fields,credits=dict(credits),records=n,sha256=h.hexdigest(),groups=sorted(groups))

def prior_observed(path,prior):
 req(file_sha(prior)==PRIOR_SHA,'exact retained V23 P25 strict failure donor raw')
 def collect(p):
  x=collections.defaultdict(list);start=None
  with p.open('rb')as f:
   for l in f:
    r=json.loads(l);s=r['stage'];
    if s=='start':start=r
    if s in ('parity_panel','nested','arm_terminal'):
     x[(r['implementation'],s)].append(r)
  return start,x
 a,aa=collect(prior);b,bb=collect(path);req(all(a[k]==b[k]for k in ('seed','runtime','schedule','checks','cases','source_witnesses','owner','W','rng')),'exact exposed prior source schedule/pre-owner')
 out={}
 for k,rr in bb.items():
  prev=aa[k];i=min(len(prev),len(rr));strict=sum(x==y for x,y in zip(prev,rr));
  # Explicitly compare observed receipts separate from owner aggregate; not a
  # parity waiver, no field normalization. Count all raw strict differences.
  def observed(x):
   if x['stage']=='parity_panel':return dict(x,owner_after={k:v for k,v in x['owner_after'].items()if k!='owner'})
   if x['stage']=='arm_terminal':return dict(x,terminal={k:v for k,v in x['terminal'].items()if k!='owner'})
   return x
  out['/'.join(k)]=dict(aligned=i,strict_raw_equal=strict,observed_receipt_only_equal=sum(observed(x)==observed(y)for x,y in zip(prev,rr)),prior=len(prev),current=len(rr))
 return dict(prior_raw_sha=PRIOR_SHA,checks=out,raw_strict_parity_waived=False)

def audit(raw,folder,vocab,diff_path,prior=None):
 req(file_sha(Path(sf.__file__))==PINS['stream_fields.py'],'exact independent typed tree auditor');ix=raw_index(raw);pr=physical.run(raw,vocab);dr=strict_diff.run(raw);req(ix['sha256']==pr['raw_complete_prefix_sha']==dr['raw_complete_prefix_sha'],'same exact actual terminal raw source/score/diff')
 out=dict(raw_sha=ix['sha256'],raw_records=ix['records'],terminal=ix['terminal'],actual_source_score_audit=pr,observed_strict_receipt_diff=dr,field_comparison=None,prior_comparison=prior_observed(raw,prior)if prior else None,release_permitted=False,raw_strict_parity_waived=False)
 if set(ix['fields'])!= {'old','kernel_v23'}:out['field_witness_status']='INCOMPLETE_NO_TWO_ACTUAL_EXPORTS';return out
 a,b=(ix['fields'][k]for k in ('old','kernel_v23'));fd=compare_fields(folder,a['field_index'],b['field_index'],diff_path)
 cp={}
 for impl,records in fd['record_fields'].items():
  actual=ix['credits'][impl];rows=[]
  for i,q in sorted(records.items()):
   if 'observed_at'not in q:continue
   ti=q['observed_at'];pid=q.get('pair_id',{}).get('value');v=ti.get('value');valid=False
   if type(v)is str:
    try:t=datetime.datetime.fromisoformat(v);valid=t.tzinfo is not None and t.utcoffset()==datetime.timedelta(0)
    except ValueError:pass
   rows.append(dict(index=i,value=v,sha=ti['sha'],pair_id=pid,actual_pair_id=actual[i]if i<len(actual)else None,actual_pair_join=bool(i<len(actual)and pid==actual[i]),parseable_utc=valid))
  cp[impl]=rows
 fd['actual_timestamp_candidate_pair_join']=cp
 n=fd['raw_difference_counts'].get('raw_leaf_or_shape_difference',0);candidate_count=len(fd['observed_at_candidate_rows']);candidate_only=bool(n>0 and n==candidate_count and all(len(cp[m])==8 and all(x['actual_pair_join']and x['parseable_utc']for x in cp[m])for m in ('old','kernel_v23')))
 # This describes observed leaf classes only, does not accept a waiver or
 # claim semantic equivalence, regardless of timestamp candidate result.
 fd['all_changed_raw_leaves_exact_observed_at_candidate']=candidate_only;out['field_comparison']=fd;out['field_witness_status']='COMPLETE_TWO_TYPED_FIELD_EXPORTS_NO_WAIVER'if a['read_only_exact']and b['read_only_exact']else'READ_ONLY_WITNESS_FAILED_NO_WAIVER';return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--fields',required=True,type=Path);p.add_argument('--vocab',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--diff',required=True,type=Path);p.add_argument('--prior',type=Path);a=p.parse_args();d=audit(a.raw,a.fields,a.vocab,a.diff,a.prior);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(dict(raw_sha=d['raw_sha'],field_witness_status=d['field_witness_status'],terminal=d['terminal'],raw_strict_parity_waived=False,field_diff=None if d['field_comparison']is None else d['field_comparison']['raw_difference_counts']),sort_keys=True))
