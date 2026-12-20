"""Frozen vs rolling maps on identical chronological held-out blocks.
A fit sees only its initial reference prefix and two completed calibration blocks.
Never consumes held-out observations/labels for adaptation or selection.
"""
from analyze_context_27 import ROOT,np,torch,json,RecencyBank,phases,select_sources,functional_sources,evaluate
from capture_rolling_27 import SEEDS,FIT,ANCHORS
import hashlib


def run(seed):
    with np.load(ROOT/'results'/f'rolling27_{seed}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    s=d['spikes'];t=d['ticks'];rec=d['records'];ch=d['zone_state'];y=d['labels'];ids=d['ids'];st=d['stages'];p=phases(t,json.loads(d['transitions'].item()));awake=np.array([np.all(p[b:e]=='awake') for b,e in rec]);assert np.array_equal(awake,d['awake']) and np.all(np.diff(t)==1)
    bank=RecencyBank(192,start_tick=int(t[0]),bands=(12,36,96));f=np.stack([bank.step(int(k),x.ravel()) for k,x in zip(t,s)])
    idx=np.arange(len(t))[:,None];last=np.maximum.accumulate(np.where(s.reshape(len(t),-1),idx,-1),axis=0);age=idx-last
    oracle=np.stack([(last>=0)&(age>=lo)&(age<hi) for lo,hi in ((0,12),(12,36),(36,96))],axis=1).astype(np.uint8);assert np.array_equal(f,oracle)
    feat=f[rec[:,1]-1];ctx=ch[rec[:,1]-1,:,:2];n=rec[FIT-1,1];rel=ch[:n,:,0]/(1+(ch[:n,:,1]/.35)**2)
    sels={'all192':tuple(range(192)),'variance52':select_sources(s[:n],rel,52,mode='variance').sources,'functional52':functional_sources(feat[:FIT],y[:FIT],3,52)}
    prefix=np.flatnonzero(st=='reference');out=dict(seed=seed,ticks=len(t),oracle_frames=len(t),digest=hashlib.sha256(f.tobytes()).hexdigest(),blocks={})
    for block in (0,1):
        test=np.flatnonzero(st==f'held{block}');r={};out['blocks'][str(block)]=dict(awake=int(awake[test].sum()),held=len(test),representations=r)
        for name,src in sels.items():
            v={};r[name]=v
            for policy in ('frozen','rolling'):
                stage1,stage2=('late','recovered0') if policy=='frozen' or block==0 else ('recovered0','recovered1')
                i1=np.flatnonzero(st==stage1);i2=np.flatnonzero(st==stage2);ii=np.r_[prefix,i1,i2,test];assert i2.max()<test.min() and i1.max()<i2.min()
                stage=np.array(['reference']*FIT+['late']*ANCHORS+['recovered']*ANCHORS+['held']*len(test))
                a=evaluate(feat[ii],ctx[ii],y[ii],ids[ii],stage,awake[ii],src,held_count=len(test));a['calibration_stages']=[stage1,stage2];v[policy]=a
            if block==0:assert v['rolling']==v['frozen']
            print(seed,block,name,{pol:{'chosen':a['chosen'],**{m:x['all']['correct'] for m,x in a['scores'].items()}} for pol,a in v.items()},flush=True)
    return out
if __name__=='__main__':
    torch.set_num_threads(1);r=[run(s) for s in SEEDS];out=dict(runs=r,oracle_frames=sum(a['oracle_frames'] for a in r));path=ROOT/'results'/'rolling_27.json';import sys
    if '--verify' in sys.argv:assert json.loads(json.dumps(out,allow_nan=False))==json.loads(path.read_text());print('exact repeat',flush=True)
    else:path.write_text(json.dumps(out,indent=2,allow_nan=False))
