"""Exact detached audit helper functions from shared 85c3a62 (independent Blue04 review)."""
import hashlib,json
import numpy as np
def hex_sha(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)

def verify_sidecar_snapshot(cases,a):
 if type(a)is not dict or type(a.get('rows')) is not int or not 1<=a['rows']<=4096 or not hex_sha(a.get('sidecar_sha')):return False
 records=a.get('sidecar_records');sources={x['key']:x for x in cases if x['split']=='train' and not x['key'].startswith('B-')}
 if type(records)is not list or len(records)!=a['rows'] or len(sources)!=16:return False
 if hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()!=a['sidecar_sha']:return False
 for r in records:
  try:
   x=sources[r['source_id']];raw=x['prompt'].encode('utf-8')
   if type(r['q_bytes']) is not str or len(r['q_bytes'])!=512:return False
   q=bytes.fromhex(r['q_bytes']);v=np.frombuffer(q,dtype='<f4')
   if not (r['current'] is True and r['role']==x['source_role'] and r['source_class']=='person' and type(r['revision'])is int and r['revision']>=0 and type(r['start'])is int and type(r['end'])is int and 0<=r['start']<r['end']<=len(raw) and raw[r['start']:r['end']].decode('utf-8')==r['identity'] and hashlib.sha256(raw).hexdigest()==r['raw_sha'] and type(r['scope']) is str and r['scope'] and type(r['occurrence_id']) is str and r['occurrence_id'] and r['q_dtype']=='float32' and r['q_shape']==[64] and len(q)==256 and hashlib.sha256(q).hexdigest()==r['q_sha'] and np.isfinite(v).all() and float(np.linalg.norm(v.astype(np.float64)))>0.):return False
  except (TypeError,KeyError,ValueError,UnicodeError):return False
 return True

def teacher_inventory(cases,teacher,failures):
 expected={x['key'] for x in cases if x['split'] in ('train','heldout') and not x['key'].startswith('B-')}
 return len(expected)==24 and len(teacher)==24 and {x['key'] for x in teacher}==expected and not failures

def paired_snapshot(arms):
 if set(arms)!= {'stock','protected','norm_sham'} or any(x.get('status')!='COMPLETE' for x in arms.values()):return False
 snapshots=[]
 for x in arms.values():
  a=x.get('A') or {};q=x.get('basis') or {}
  fields=(x.get('anchor'),a.get('owner'),a.get('W'),a.get('rows'),a.get('sidecar_sha'),q.get('basis_sha'))
  if not all(v is not None for v in fields) or type(fields[3]) is not int or fields[3]<=0 or not hex_sha(fields[4]):return False
  snapshots.append(fields)
 return len(set(snapshots))==1

