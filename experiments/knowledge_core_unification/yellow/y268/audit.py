"""Independent audit of raw projected physical evidence; no native execution."""
import argparse,base64,json
from hashlib import sha256
from pathlib import Path
import numpy as np
SEEDS=(21611,21613,21617)
SPLITS=('basis','fit','val','gaincal','held')
COUNTS=(8,16,16,16,8)
def decode(x):
    raw=base64.b64decode(x['base64'],validate=True);assert sha256(raw).hexdigest()==x['sha256']
    v=np.frombuffer(raw,dtype='<f4').reshape(x['shape']);assert np.isfinite(v).all();return v
def verify(d):
    assert d['assets']=={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    x=d['capture'];W=decode(x['encoder']);assert W.shape==(128,256)
    assert x['seed'] in SEEDS and x['physical_ticks']==1056 and x['rollback_exact'] and x['native_projection_verified'] and x['no_native_training']
    rows=x['rows'];assert len(rows)==128
    sources=[{r['source'] for r in rows if r['split']==k} for k in SPLITS]
    cues=[{r['cue'] for r in rows if r['split']==k} for k in SPLITS]
    pins=[{json.dumps(p,sort_keys=True) for r in rows if r['split']==k for p in r['pins']} for k in SPLITS]
    assert list(map(len,sources))==list(COUNTS) and list(map(len,cues))==[2]*5
    for sets in (sources,cues,pins):assert not any(sets[i]&sets[j] for i in range(len(sets)) for j in range(i))
    tickcount=zero=0;maxerror=0.;reference={};vectors={}
    for r in rows:
        a=decode(r['raw']);b=decode(r['vectors']);w=np.array(r['winners'])
        n=len(r['gains'])*4
        assert a.shape==(n,128) and b.shape==(n,256) and w.shape==(n,) and np.all(w>=0) and np.all(w<=128)
        assert r['gains'][0]==.2 and len({json.dumps(p,sort_keys=True) for p in r['pins']})>=2
        y=(a*(w>0)[:,None])@W;err=float(np.max(abs(y-b)));maxerror=max(maxerror,err)
        np.testing.assert_allclose(y,b,atol=2e-6,rtol=1e-6)
        assert np.all(b[w==0]==0)
        tickcount+=n;zero+=int((w==0).sum())
        if r['source'] in reference:np.testing.assert_array_equal(reference[r['source']],b[:4])
        else:reference[r['source']]=b[:4].copy()
    assert tickcount==x['physical_ticks']
    collision=[]
    for part in SPLITS:
        keys=sources[SPLITS.index(part)]
        for width in (256,512):
            q=[reference[k][3] if width==256 else np.r_[reference[k][1],reference[k][3]] for k in keys]
            unique=len({v.tobytes() for v in q})
            collision.append(dict(split=part,width=width,n=len(q),unique=unique,zeros=int(sum(np.linalg.norm(v)<=1e-12 for v in q))))
    return dict(seed=x['seed'],physical_ticks=tickcount,zero_event_ticks=zero,max_projection_difference=maxerror,
                reference_cue_collision=collision,model_status=[dict(width=r['width'],status=r['status']) for r in d['evaluation']])
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    rows=[verify(json.loads(x.read_text())) for x in a.paths];assert len({r['seed'] for r in rows})==len(rows)
    out=dict(rows=rows,physical_ticks=sum(r['physical_ticks'] for r in rows))
    if a.out:a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
