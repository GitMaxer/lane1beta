"""Own-history calibration, fixed head, unseen cues. No held-out labels enter fitting/selection."""
from capture_context_27 import ROOT,SEEDS,FIT,ANCHORS,HELD,np,torch,json
from analyze_alignment_26 import head,normalized,logits,score
from ziwago.scco.representation_alignment import fit_alignment,functional_sources
from ziwago.scco.contextual_adaptation import ReferenceBank,fit_context
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.state_compilation import select_sources
from analyze_sleep_10 import phases
import hashlib


def losses(p,y):return -p.log_softmax(1)[torch.arange(len(y)),torch.tensor(y)].numpy()

def evaluate(features,ctx,y,ids,stage,awake,src,held_count=HELD):
    n=len(y);x=features[:,:,src].reshape(n,-1);h=head(x,y,0,FIT);z=normalized(x,h);fz=np.tile(np.array(src)//64,3)
    checksum=hashlib.sha256(b''.join(v.numpy().tobytes() for v in h)).hexdigest()
    bank=ReferenceBank(z.shape[1],ANCHORS)
    for i in range(ANCHORS):bank.remember(i,z[i])
    bank.freeze();cal=np.flatnonzero(np.isin(stage,['late','recovered']));tr=cal[ids[cal]<8];val=cal[ids[cal]>=8];test=np.flatnonzero(stage=='held')
    assert len(tr)==16 and len(val)==8 and len(test)==held_count and not set(ids[cal])&set(ids[test])
    rr=bank.targets(ids[tr].tolist());params={};maps={};supports={}
    for mode in ('static','context','context_shuffled'):
        q=ctx[tr] if mode!='context_shuffled' else ctx[tr][np.random.default_rng(71).permutation(len(tr))]
        m=fit_context(bank,ids[tr].tolist(),z[tr],q,fz,contextual=mode!='static')
        maps[mode],supports[mode]=m.transform(z,ctx,return_support=True);params[mode]=m.payload_bytes
    m=fit_alignment(z[tr],rr,mode='paired');maps['paired']=m.transform(z);params['paired']=m.payload_bytes
    maps['fixed']=z;params['fixed']=0
    vl={k:losses(logits(a[val],h),y[val]) for k,a in maps.items()}
    # Predefined admission rule; no held-out labels. Shuffled pairs are a negative control only.
    candidates=[];qualification={}
    for k in ('static','context','paired'):
        d=vl['fixed']-vl[k];gain=float(d.mean());wins=int((d>1e-6).sum());eligible=gain>=.02 and wins>=3
        qualification[k]=dict(gain=gain,wins=wins,eligible=eligible)
        if eligible:candidates.append((gain,k))
    chosen=max(candidates)[1] if candidates else 'fixed';maps['fec']=maps[chosen];params['fec']=params[chosen]
    result={}
    for name,a in maps.items():
        p=logits(a[test],h);ok=awake[test];r=dict(all=score(p,y[test]),awake=score(p[ok],y[test][ok]) if ok.any() else None,bytes=params[name],val_nll=float(losses(logits(a[val],h),y[val]).mean()),val_mse=float(np.mean((np.clip(a[val],-8,8)-bank.targets(ids[val].tolist()))**2)))
        if name in supports:r['test_support_fraction']=float(supports[name][test].mean());r['test_fully_supported']=int(supports[name][test].all(1).sum())
        result[name]=r
    # Diagnostic supervised output fitted on the same 16 replay rows; not used by FEC.
    hn=head(x[tr],y[tr],0,len(tr));from analyze_order_25 import predict
    pn=predict(x[test],hn);ok=awake[test];result['new_head']=dict(all=score(pn,y[test]),awake=score(pn[ok],y[test][ok]) if ok.any() else None)
    assert checksum==hashlib.sha256(b''.join(v.numpy().tobytes() for v in h)).hexdigest()
    return dict(scores=result,chosen=chosen,qualification=qualification,reference_bytes=bank.payload_bytes,reference_ids=list(range(ANCHORS)),fit_ids=ids[tr].tolist(),val_ids=ids[val].tolist(),test_ids=ids[test].tolist(),old_head_unchanged=True,fit_context_range=[ctx[tr].min(0).tolist(),ctx[tr].max(0).tolist()],test_context_range=[ctx[test].min(0).tolist(),ctx[test].max(0).tolist()])


def analyze(seed):
    with np.load(ROOT/'results'/f'context27_{seed}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    s=d['spikes'];t=d['ticks'];rec=d['records'];ch=d['zone_state'];y=d['labels'];ids=d['ids'];st=d['stages'];p=phases(t,json.loads(d['transitions'].item()));awake=np.array([np.all(p[b:e]=='awake') for b,e in rec]);assert np.array_equal(awake,d['awake'])
    assert np.all(np.diff(t)==1) and len(y)==FIT+2*ANCHORS+HELD
    bank=RecencyBank(192,start_tick=int(t[0]),bands=(12,36,96));f=np.stack([bank.step(int(k),a.ravel()) for k,a in zip(t,s)])
    idx=np.arange(len(t))[:,None];last=np.maximum.accumulate(np.where(s.reshape(len(t),-1),idx,-1),axis=0);age=idx-last
    oracle=np.stack([(last>=0)&(age>=lo)&(age<hi) for lo,hi in ((0,12),(12,36),(36,96))],axis=1).astype(np.uint8);assert np.array_equal(f,oracle)
    features=f[rec[:,1]-1];ctx=ch[rec[:,1]-1,:,:2];n=rec[FIT-1,1];release=ch[:n,:,0]/(1+(ch[:n,:,1]/.35)**2)
    sels={'all192':tuple(range(192)),'variance52':select_sources(s[:n],release,52,mode='variance').sources,'functional52':functional_sources(features[:FIT],y[:FIT],3,52)}
    out=dict(seed=seed,ticks=len(t),awake_held=int(awake[st=='held'].sum()),held=HELD,oracle_frames=len(t),digest=hashlib.sha256(f.tobytes()).hexdigest(),sources=sels,representations={})
    for k,src in sels.items():
        a=evaluate(features,ctx,y,ids,st,awake,src);out['representations'][k]=a
        print(seed,k,'held awake',out['awake_held'],'chosen',a['chosen'],{m:r['all']['correct'] for m,r in a['scores'].items()},flush=True)
    return out

if __name__=='__main__':
    torch.set_num_threads(1);runs=[analyze(seed) for seed in SEEDS];out=dict(runs=runs,fit=FIT,anchors=ANCHORS,held=HELD,oracle_frames=sum(r['oracle_frames'] for r in runs))
    path=ROOT/'results'/'contextual_27.json';import sys
    if '--verify' in sys.argv:assert json.loads(json.dumps(out,allow_nan=False))==json.loads(path.read_text());print('exact repeat',flush=True)
    else:path.write_text(json.dumps(out,indent=2,allow_nan=False))
