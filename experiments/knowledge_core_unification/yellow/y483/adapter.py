"""Independent read-only verification of native pre-tick capture schema.
Current frame only used for independent target reconstruction, never features.
"""
from hashlib import sha256
import numpy as np
import json
from pathlib import Path
FIT=(27911,27913,27915,27917,27919,27921);CAL=(27923,27925,27927);HELD=(27929,27931,27933,27935,27937,27939)
PYR=('v_s','v_d','v_a','refr','ca','energy','ado_i','allo','noise');DEN=('branch_v','plateau');STAT=('mean','std','min','max','q10','median','q90','positive_fraction','zero_fraction')

def req(c):
 if not c:raise ValueError('invalid native pre-tick receipt')
def unpack(v):
 b=bytes.fromhex(v['data']);req(sha256(b).hexdigest()==v['sha']);a=np.frombuffer(b,dtype=v['dtype']).reshape(v['shape']);req(np.isfinite(a).all());return a

def stat(a):
 x=np.asarray(a,dtype='f8').ravel();return [float(x.mean()),float(x.std()),float(x.min()),float(x.max()),*map(float,np.quantile(x,[.1,.5,.9])),float(np.mean(x>0)),float(np.mean(x==0))]
def vec(x,n):
 a=np.asarray(x,dtype='f8');req(a.shape==(n,) and np.isfinite(a).all());return a.tolist()
def boolpair(a):return type(a) is list and len(a)==2 and all(type(q) is bool for q in a)
def pre_features(pre,z):
 """Live-independent feature adapter: accepts only actual before-tick map.
 No frame/label/answer required, can be called at prediction time."""
 req(type(z) is int and z in (0,1));req(len(pre['chem'])==len(pre['phys'])==len(pre['pyr_raw'])==2);chem=np.array([vec(x,4) for x in pre['chem']]);req(np.all(chem>=0));safe=pre['phase']=='awake' and min(chem[:,0])>=.25 and max(chem[:,1].max(),chem[:,3].max())<=.75
 mesh=vec(pre['mesh'],9);q=vec(pre['input'],9);req(len(pre['history'])==8 and all(boolpair(x) for x in pre['history']));h=np.asarray(pre['history'],dtype=bool)
 p=pre['phys'][z];req(set(p['pyr'])==set(PYR) and set(p['dendrite'])==set(DEN));raw=pre['pyr_raw'][z];vs=unpack(raw['v_s']);vd=unpack(raw['v_d']);refr=unpack(raw['refr']);req(vs.shape==vd.shape==refr.shape and vs.size==128)
 for name,a in [('v_s',vs),('v_d',vd),('refr',refr)]:req(np.allclose(stat(a),p['pyr'][name],rtol=0,atol=1e-12))
 eligible=refr<=0;fraction=float(np.mean(eligible));req(abs(fraction-p['refr_eligible'])<=1e-12);thr=float(vs[eligible].max()) if eligible.any() else float(vs.min()-50.)
 phys=[*([v for name in PYR for v in vec(p['pyr'][name],9)]),*([v for name in DEN for v in vec(p['dendrite'][name],9)]),fraction,*mesh]
 chemv=np.r_[chem[z],chem[1-z]].tolist();hh=h[:,[1-z,z]].ravel().astype(float).tolist()
 return dict(chem=chemv,phys=phys,q=q,history=hh,threshold=thr,safe=bool(safe))
def load(path):
 d=json.loads(Path(path).read_text());seed=d['seed'];req(seed in FIT+CAL+HELD and d['status']=='complete' and d['cohort']==('fit' if seed in FIT else 'cal' if seed in CAL else 'held') and len(d['rows'])==120 and tuple(d['stat_names'])==STAT and tuple(d['pyr_names'])==PYR and tuple(d['dendrite_names'])==DEN and len(d['warmup_events'])==8 and all(boolpair(x) for x in d['warmup_events']));hist=list(d['warmup_events']);out=[];last=None
 for r in d['rows']:
  pre=r['pre'];f=r['frame'];tick=f['tick'];req(type(tick) is int and pre['clock']==[tick-1,tick-1] and (last is None or tick==last+1));last=tick;req(pre['history']==hist[-8:] and all(boolpair(x) for x in pre['history']));req(type(pre['context']) is int and 0<=pre['context']<4 and type(pre['slot']) is int and 0<=pre['slot']<8)
  sp=unpack(f['spikes']);src=unpack(f['source']);req(sp.shape==(2,1,128));active=f['active'];req(set(active)<=set((0,1)));labels=[bool(z in active and np.any(sp[z]>0) and np.any(src==z)) for z in range(2)];req(r['targets']==labels and boolpair(r['targets']));hist.append(labels)
  for z in range(2):out.append(dict(tick=tick,pre_tick=tick-1,history_end=tick-1,column=z,event=labels[z],pre=pre_features(pre,z)))
 req(len(out)==240 and d['physical_ticks']>=128)
 return dict(owner=seed,cohort=d['cohort'],trained=d['trained'],rows=out,archive_sha=sha256(Path(path).read_bytes()).hexdigest(),physical_ticks=d['physical_ticks'])
