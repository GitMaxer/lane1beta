"""Read-only actual A2939 raw source/selected-pole geometry localization.
No response IDs accessed or reconstructed; IDF exact score not reconstructed.
"""
import argparse,base64,json,hashlib
from pathlib import Path
import numpy as np

def vec(x):
 return np.frombuffer(base64.b64decode(x['b64']),dtype=np.float32).reshape(x['shape']).astype(np.float64).reshape(-1)
def cosine(x,y):
 n=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/n)if n>0 else None

def audit(p):
 key_by_row={};last={};held=[]
 for l in p.open():
  x=json.loads(l);st=x.get('stage')
  if st=='scoped_ca3_write':key_by_row[x['row']]=tuple(x['key'])
  elif st=='ca3_write':last[x['selected']]=dict(pole=x['pole_after'],sdr=x['sdr_after'],salience=x['salience_after'])
  elif st=='panel'and x.get('tag')=='post-A'and x.get('split')=='heldout':held.append(x)
 result=[]
 for x in held:
  begin=next(t for t in x['scoped']if t['stage']=='scoped_query_begin');k=tuple(begin['key']);eligible=[i for i,v in key_by_row.items()if v==k];clean=[t for t in x['events']if t['stage']=='ca3_cleanup'];steps=[t for t in x['scoped']if t['stage']=='scoped_cleanup'];assert len(clean)==len(steps)
  for phase,(r,s)in enumerate(zip(clean,steps)):
   # For explicit refusal, actual returned pole is normalized transformed
   # source q (no admitted native row), so numeric mixed q is available.
   # For admitted row, actual mixed q numeric is not recorded separately.
   raw=vec(r['q']);sdr=vec(r['sdr']);mixed=vec(r['pole'])if s['authority'] is False else None
   rows=[]
   for i in eligible:
    z=last[i];pole=vec(z['pole']);w=vec(z['sdr']);rows.append(dict(row=i,raw_cos=cosine(raw,pole),refused_actual_transformed_cos=cosine(mixed,pole)if mixed is not None else None,raw_sdr_overlap_nonzero=int(np.count_nonzero((sdr>0)&(w>0))),raw_sdr_cos=cosine(sdr,w),actual_row_salience=float(z['salience'])))
   result.append(dict(source=x['key'],role=x['role'],phase=phase,reason=s['reason'],authority=s['authority'],observed_rows=rows))
 return dict(file_sha=hashlib.sha256(p.read_bytes()).hexdigest(),held_records=result,native_exact_IDF_score_reconstructed=False,response_ids_used=False)
def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();rows={m:audit(p.root/f'A2939_{m}.jsonl')for m in ('witness','witness_geometry','witness_geometry_sham')}
 with p.out.open('x')as f:json.dump(rows,f,sort_keys=True,indent=2,allow_nan=False)
 for m,x in rows.items():
  print(m)
  for q in x['held_records']:
   if q['role']=='giver':print(q)
if __name__=='__main__':main()
