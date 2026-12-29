"""Independent actual native read receipt and matched-angle comparison.
Source-key descriptive geometry only, not a decoder or semantic answer score.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
MODES=('raw','physiology','input_only','matched_sham','wrong_identity')
def unit(x):
 a=np.asarray(x,float);n=np.linalg.norm(a);return a/n if n>1e-12 else None
def cosine(a,b):
 x,y=unit(a),unit(b);return float(x@y)if x is not None and y is not None else None
def proto(rows,channel,only_eventful=False):
 groups={}
 for r in rows:
  x=r['native_read'];v=x[channel]['v'];u=unit(v)
  if u is not None and (not only_eventful or x['eventful']):groups.setdefault(tuple(r['key']),[]).append(u)
 return {k:unit(np.mean(v,axis=0))for k,v in groups.items()}
def margin(row,channel,ps,eventful=False):
 x=row['native_read'];k=tuple(row['key'])
 if (eventful and not x['eventful'])or k not in ps or len(ps)<2:return None
 u=unit(x[channel]['v'])
 if u is None:return None
 own=float(u@ps[k]);rival=max(float(u@v)for k2,v in ps.items()if k2!=k and v is not None);return own-rival

def audit(raw):
 assert raw['status']=='SOURCE_ONLY_NATIVE_PHYSICAL_ATLAS_NOT_ACCEPTED';assert raw['physical_read_ca3_trace_ablated'] is True
 assert raw['seed']==3011 and raw['geometry']==[2,128] and raw['calibration']['observations']==16 and raw['calibration']['keys']==8
 cal=raw['calibration_reads'];assert len(cal)==16 and all(r['native_read']['owner_restored']for r in cal)
 pp=proto(cal,'physical');pr=proto(cal,'read',True)
 panels={a['mode']:a for a in raw['panels']};assert tuple(panels)==MODES
 bysource={m:{v['source']:v for v in x['held']}for m,x in panels.items()};writes={m:{x['source']:x for x in p['writes']}for m,p in panels.items()};assert all(len(p['held'])==8 and len(p['writes'])==16 for p in panels.values())
 matched=[]
 for ss in (bysource,writes):
  for src in ss['physiology']:
   t=ss['physiology'][src]['angle'];assert all(abs(ss[m][src]['angle']-t)<1e-12 for m in MODES[1:]);assert ss['raw'][src]['angle']==0;matched.append(t)
 summary={}
 for mode,p in panels.items():
  row_map={x['row']:tuple(x['key'])for x in p['writes']};assert len(row_map)==p['bank_rows']
  for w in p['writes']:assert row_map[w['row']]==tuple(w['key'])
  checked=[]
  for r in p['held']:
   n=r['native_read'];assert n['owner_restored'] and n['ticks']==len(n['frames']) and n['decoder_read_ticks']>0 and n['prep_ticks']>0
   if r['authority']:assert r['row'] in row_map and row_map[r['row']]==tuple(r['key']) and r['candidate_score']>=.25
   else:assert r['row'] is None
   q0=raw['source'][r['source']]['q']['v'];uv=cosine(q0,r['attempted']['v']);assert abs(uv-math.cos(r['angle']))<2e-6
   checked.append(dict(source=r['source'],role=r['role'],authority=r['authority'],score=r['candidate_score'],physical_margin=margin(r,'physical',pp),native_read_margin=margin(r,'read',pr,True),eventful=n['eventful'],read_norm=float(np.linalg.norm(n['read']['v'])),prep_ticks=n['prep_ticks'],read_ticks=n['decoder_read_ticks']))
  pairs={}
  for r in p['held']:
   scene=r['source'].rsplit(':',1)[0];pairs.setdefault(scene,[]).append(r)
  pairrows=[]
  for scene,(a,b)in sorted(pairs.items()):
   x,y=a['native_read'],b['native_read'];pairrows.append(dict(scene=scene,query_distinct=a['selected']['sha']!=b['selected']['sha'],physical_distinct=x['physical']['sha']!=y['physical']['sha'],read_distinct=x['read']['sha']!=y['read']['sha'],both_eventful=x['eventful']and y['eventful'],physical_distance=float(np.linalg.norm(np.asarray(x['physical']['v'])-np.asarray(y['physical']['v']))),read_distance=float(np.linalg.norm(np.asarray(x['read']['v'])-np.asarray(y['read']['v'])))))
  physical_m=[x['physical_margin']for x in checked if x['physical_margin']is not None];read_m=[x['native_read_margin']for x in checked if x['native_read_margin']is not None]
  summary[mode]=dict(bank_rows=p['bank_rows'],authority=sum(r['authority']for r in checked),giver_authority=sum(r['authority']and r['role']=='giver'for r in checked),receiver_authority=sum(r['authority']and r['role']=='receiver'for r in checked),eventful=sum(r['eventful']for r in checked),physical_correct=sum(x>0 for x in physical_m),physical_available=len(physical_m),physical_median_margin=float(np.median(physical_m))if physical_m else None,native_read_correct=sum(x>0 for x in read_m),native_read_available=len(read_m),native_read_median_margin=float(np.median(read_m))if read_m else None,distinct_physical_pairs=sum(x['physical_distinct']for x in pairrows),distinct_eventful_read_pairs=sum(x['read_distinct']and x['both_eventful']for x in pairrows),per_source=checked,pairs=pairrows)
 ctrl=panels['physiology']['wrong_role_lookup_only'];assert len(ctrl)==8
 for r in ctrl:
  if r['authority']:
   p=panels['physiology'];row_map={x['row']:tuple(x['key'])for x in p['writes']};assert row_map[r['row']]==tuple(r['key'])
 return dict(calibration_keys=len(pp),calibration_native_read_keys=len(pr),calibration_eventful=sum(x['native_read']['eventful']for x in cal),matched_angles_n=len(matched),matched_angle_min=min(matched),matched_angle_max=max(matched),negative=raw['negative'],wrong_role_lookup_authority=sum(x['authority']for x in ctrl),wrong_role_false_authority=0,summary=summary,actual_physical_ticks=sum(x['native_read']['ticks']for x in cal)+sum(r['native_read']['ticks']for p in panels.values()for r in p['held']),no_semantic_claim=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=json.loads(a.raw.read_text());r=audit(raw);r['raw_sha256']=hashlib.sha256(a.raw.read_bytes()).hexdigest()
 with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
 print(json.dumps({k:v for k,v in r.items()if k!='summary'},indent=2));print({m:{k:v for k,v in x.items()if k not in ('per_source','pairs')}for m,x in r['summary'].items()})
if __name__=='__main__':main()
