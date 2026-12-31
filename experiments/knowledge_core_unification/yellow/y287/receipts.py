"""Independent audit of long phase-conditioned paired native receipts."""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y270.identify import Response,ANCHORS,LAMBDAS,MODES
SEEDS=(22001,22003,22007)
SPLITS=('fit','val','gaincal','held')
COUNTS=(12,8,8,8)
MID=(.4,.5,.6,.7)

def paired(d):
    assert d['assets']=={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    c=d['capture'];W=decode(c['encoder']);assert W.shape==(128,256)
    assert c['seed'] in SEEDS and c['physical_ticks']==4256 and c['rollback_exact'] and c['native_projection_verified'] and c['no_native_training']
    rows=c['rows'];assert len(rows)==152
    rec=c['recurrent'];assert sha256(json.dumps(rec,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==c['recurrent_pin']
    targets=np.array(rec['targets']);weights=decode(rec['weights']);initial=decode(rec['initial'])
    assert targets.shape==weights.shape and targets.shape[0]==128 and np.all((targets>=0)&(targets<128)) and initial.shape==(128,)
    base=float(rec['base_retention']);assert np.isfinite(base)
    recurrence_checks=0;recurrence_delta=0.;carrying_ticks=0
    sets=[[{key(r) for r in rows if r['split']==k} for k in SPLITS] for key in (lambda r:r['source'],lambda r:r['cue'])]
    assert list(map(len,sets[0]))==list(COUNTS) and list(map(len,sets[1]))==[2]*4
    pins=[{json.dumps(p,sort_keys=True) for r in rows if r['split']==k for p in r['pins']} for k in SPLITS]
    for collection in (*sets,pins):assert not any(collection[i]&collection[j] for i in range(len(collection)) for j in range(i))
    groups={};ticks=0;projerr=0.;silents=0
    for r in rows:
        a=decode(r['raw']);b=decode(r['vectors']);w=np.array(r['winners']);u=decode(r['inputs']);cue=decode(r['cue_vector'])
        assert a.shape==(28,128) and b.shape==(28,256) and w.shape==(28,) and u.shape==(2,64) and cue.shape==(64,)
        assert np.all((w>=0)&(w<=128)) and len({json.dumps(p,sort_keys=True) for p in r['pins']})>=2 and r['sign'] in (-1,1) and r['gains'][0]==.2
        g=r['gains'][1];assert g in (ANCHORS if r['split'] in ('fit','val') else MID)
        np.testing.assert_allclose(np.linalg.norm(u,axis=1),np.linalg.norm(cue),atol=2e-6,rtol=2e-6)
        np.testing.assert_allclose(u@cue/(np.linalg.norm(cue)**2),np.sqrt(1-np.array(r['gains'])**2),atol=2e-6,rtol=1e-6)
        y=(a*(w>0)[:,None])@W;projerr=max(projerr,float(np.max(abs(y-b))))
        np.testing.assert_allclose(y,b,atol=2e-6,rtol=1e-6);assert np.all(b[w==0]==0)
        phys=r['physiology'];assert len(phys)==28
        for i,v in enumerate(phys):
            assert v['zonal']==int(w[i]) and v['zonal']+v['recurrent']+v['silent']==128
            fmap=np.asarray(v['source_map']);assert fmap.shape==(128,) and fmap.dtype.kind in 'iu' and np.all((fmap>=-2)&(fmap<=1))
            assert int(np.count_nonzero(fmap>=0))==v['zonal'] and int(np.count_nonzero(fmap==-2))==v['recurrent'] and int(np.count_nonzero(fmap==-1))==v['silent']
            assert np.array_equal(fmap==-1,a[i]==0.)
            assert len(v['zone_spike_counts'])==2 and all(np.isfinite(v['zone_spike_counts'])) and all(x>=0 for x in v['zone_spike_counts'])
            if i:assert v['tick']==phys[i-1]['tick']+1
            ch=v['chemistry']
            if ch is not None:
                assert ch['tick']==v['tick'] and np.asarray(ch['zone_state']).shape==(2,3) and np.isfinite(ch['zone_state']).all()
                assert all(np.isfinite(q) for q in ch['global_state'].values())
        prev=initial
        for i,v in enumerate(phys):
            ch=v['chemistry'];ach=.5 if ch is None else max(0.,min(2.,float(ch['global_state'].get('ach',.5))))
            retention=np.float32(max(.35,min(.92,base*(.75+.5*ach))))
            field=np.zeros(128,dtype=np.float32);np.add.at(field,targets.ravel(),(prev[:,None]*weights).ravel())
            expected=np.clip(retention*(np.float32(.85)*prev+np.float32(.15)*field),0.,2.)
            if w[i]==0:
                err=float(np.max(abs(expected-a[i])));recurrence_delta=max(recurrence_delta,err);recurrence_checks+=128
                np.testing.assert_allclose(expected,a[i],atol=2e-6,rtol=1e-6)
                assert v['recurrent']==int(np.count_nonzero(a[i]>0.))
                carrying_ticks+=int(np.any(a[i]>0))
            prev=a[i]
        ticks+=28;silents+=int((w==0).sum());k=(r['split'],r['source'],g)
        pair=groups.setdefault(k,{});assert r['sign'] not in pair
        pair[r['sign']]=(r,b,w,u,cue)
    assert ticks==c['physical_ticks'] and len(groups)==76
    result=[];ref={};refused=[]
    for (split,source,g),pair in groups.items():
        assert set(pair)=={-1,1}
        minus,bm,wm,um,cm=pair[-1];plus,bp,wp,up,cp=pair[1]
        assert minus['pins']==plus['pins'] and minus['cue']==plus['cue'] and minus['ids']==plus['ids']
        np.testing.assert_array_equal(cm,cp)
        np.testing.assert_allclose((up+um)/2,np.sqrt(1-np.array([.2,g])[:,None]**2)*cp,atol=2e-6,rtol=1e-6)
        np.testing.assert_allclose((up[1]-um[1])/(2*g),(up[0]-um[0])/(2*.2),atol=2e-6,rtol=1e-6)
        refm=np.flatnonzero(wm[:4]>0);refp=np.flatnonzero(wp[:4]>0)
        tar_m=np.flatnonzero(wm[4:]>0)+4;tar_p=np.flatnonzero(wp[4:]>0)+4
        if len(refm)!=1 or len(tar_m)!=8 or not np.array_equal(refm,refp) or not np.array_equal(tar_m,tar_p):
            refused.append(dict(split=split,source=source,gain=g));continue
        odd=(bp.astype(float)-bm.astype(float))/2
        even=(bp.astype(float)+bm.astype(float))/2
        inp=(up[1].astype(float)-um[1].astype(float))/2
        if source in ref:np.testing.assert_array_equal(ref[source],odd[refm[0]])
        else:ref[source]=odd[refm[0]]
        result.append(dict(split=split,source=source,gain=g,z=odd[tar_m],ref=odd[refm[0]],input=inp,
                           event_ticks=(tar_m+1).tolist(),reference_tick=int(refm[0]+1),
                           odd_norm=np.linalg.norm(odd[tar_m],axis=1).tolist(),even_norm=np.linalg.norm(even[tar_m],axis=1).tolist()))
    return result,dict(physical_ticks=ticks,zero_event_ticks=silents,projection_max_error=projerr,recurrence_coordinate_checks=recurrence_checks,recurrence_max_error=recurrence_delta,carrying_ticks=carrying_ticks,pairs=len(groups),admitted=len(result),refused=refused)

