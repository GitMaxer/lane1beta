import json,hashlib
def reduce_pair(raw):
 n=list(map(json.loads,raw.decode().splitlines()));a={m:[z for z in n if z['device']==m]for m in ('cpu_stock','gpu_stock','cpu_common','gpu_common')}
 out={'format':'native-first-basal-v1','full_raw_sha256':hashlib.sha256(raw).hexdigest(),'full_raw_bytes':len(raw),'full_raw_rows':len(n),'runs':{}}
 for m,v in a.items():
  # Full actual first-tick inputs and delivered event vectors; no invented data.
  out['runs'][m]=[z for z in v if z['stage'] in ('start','initial_move','physiology_before_move','physiology_after_move','basal','basal_terminal','learn','projector','train','train_failure','summary')]
 return out
