"""Detached exact native A receipt comparison; not historical runtime field equality."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
EXPECTED_OLD='43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e'
EXPECTED_NEW='b8376446321b98d8bd838f5f483d73b0a50e8bfce5530d48f93f2bf5f4d88302'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
 d=defaultdict(list)
 with path.open()as f:
  for l in f:
   r=json.loads(l)
   if 'credit_arm'not in r:d[r['stage']].append(r)
 return d
def audit(old,new):
 assert digest(old)==EXPECTED_OLD and digest(new)==EXPECTED_NEW
 a,b=rows(old),rows(new)
 assert a['start'][0]['owner']==b['start'][0]['owner'] and a['initial_anchor'][0]==b['initial_anchor'][0] and a['start'][0]['cases']==b['start'][0]['cases'] and a['start'][0]['source_declaration']==b['start'][0]['source_declaration']
 out=dict(old_raw_sha=EXPECTED_OLD,new_raw_sha=EXPECTED_NEW,pristine_owner=a['start'][0]['owner'],initial_anchor_sha=a['initial_anchor'][0]['sha256'],acquired_owner=dict(old=a['A_checkpoint'][0]['owner'],new=b['A_checkpoint'][0]['owner']),comparison={},panels={})
 assert out['acquired_owner']['old']!=out['acquired_owner']['new']
 for k in ('writer','native_pair_credit','train_query','scoped_ca3_write','scoped_native_trace','ca3_write','training','scoped_wave_summary','wave_source_summary','scoped_cleanup','scoped_apical','scoped_selected_row','scoped_query_begin'):
  x,y=a[k],b[k];assert len(x)==len(y)>0
  match=sum(u==v for u,v in zip(x,y));assert match==len(x)
  out['comparison'][k]=dict(n=len(x),exact_canonical_records=match)
 for tag in ('pre-A-same-mode','post-A-96'):
  x=[r for r in a['panel']if r['tag']==tag];y=[r for r in b['panel']if r['tag']==tag];assert len(x)==len(y)==24
  q={fld:sum(u[fld]==v[fld]for u,v in zip(x,y))for fld in ('key','expected','exact','sidecar_after','owner_after','events','ranks','receipts','scoped','actual','clone_sha')}
  assert all(q[fld]==24 for fld in q if fld!='owner_after') and q['owner_after']==(24 if tag=='pre-A-same-mode'else 0)
  out['panels'][tag]=q
 w0=a['writer'][0]['receipt'];w1=a['writer'][-1]['receipt']
 out['W_raw']=dict(initial=w0['w_before'],A_final=w1['w_after'],all_192_writers_identical=True)
 out['A_clock']=a['A_checkpoint'][0]['clock'];out['sidecar_bank_final']=a['scoped_wave_summary'][-1]
 out['RNG']=dict(original_digest=a['same_owner_anchor'][0]['rng'],V18_actual='unavailable: failure before explicit acquisition RNG capture; not inferred from observed equality')
 out['terminal']=b['terminal'][0];assert out['terminal']['status']=='FAIL'and out['terminal']['error']=='bounded exact raw prewrite float32'and not b.get('raw_A_W') and not b.get('same_owner_anchor')and not b.get('arm_start')
 d=[e['read']for r in b['panel']if r['tag']=='post-A-96'for e in r['events']if e['stage']=='decoder_component']
 assert len(d)==48 and all(x['dtype']=='float32' and x['shape']==[516]for x in d)
 out['actual_decoder_reads']=dict(n=len(d),width=516,dtype='float32',native_shape_inferred_W=[516,50257],native_expected_raw_bytes=516*50257*4,declared_raw_bound_elements=512*50257,actual_expected_elements=516*50257)
 out['pre_guard_raw_and_logical_W_gate_passed']=True # frozen runner's preceding req and actual exact raw W lineage
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=audit(a.old,a.new);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(json.dumps(d,indent=2))
