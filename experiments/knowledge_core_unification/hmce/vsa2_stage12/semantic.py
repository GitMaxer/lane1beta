"""Native Wave20 stock/HMT sensor observations, no timestamp metadata or teacher outputs."""
import argparse,json,random,itertools
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage10.factors import views
from ..vsa2_stage11 import composition as co,readout as ro
from ..vsa2_stage9.local_readout import fit
from ..vsa2_stage6.polysemy import lex_features
from ..vsa2_stage7.physical import clock
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from .geometry import unit
from .temporal import ArrivalLedger,Identity

def make(seed):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    return Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)

def observed(c,ids):
    # Explicit HMT lens, not a replacement for the learned stock router.
    t=c.vsa_encoder.compile_harmonic_microzones(ids)
    assert t.flat.shape==(len(ids),64) and t.bins.shape==(len(ids),8,5)
    native=np.stack([c.get_vec64(i).detach().float().cpu().numpy() for i in ids])
    return native,t.flat.astype(float)

def order(a):
    if len(a)==0:return np.zeros(192)
    w=np.linspace(-1,1,len(a));transition=np.mean(a[:-1]*np.roll(a[1:],7,axis=1),axis=0) if len(a)>1 else np.zeros(64)
    return np.r_[unit(a.mean(0)),unit(np.mean(w[:,None]*a,axis=0)),unit(transition)]/np.sqrt(3.)

def data_for(c):
    data=[]
    for g,p,t,fs in co.corpus():
        s,e,v=views(c,t);a,h=observed(c,s.ids)
        pieces=[c.decode_tokens([i]) for i in s.ids];cuts=[j for j,t in enumerate(pieces) if ',' in t or ';' in t];bounds=[-1]+cuts+[len(pieces)]
        for ix,w in enumerate(('head','second','third','tail')):
            idx=np.arange(bounds[ix]+1,bounds[ix+1]) if ix+1<len(bounds) else np.array([],int)
            n=order(a[idx]);m=order(h[idx]);lex=v[w][1];v['ord_'+w]=(n,lex);v['hmt_'+w]=(m,lex);v['joint_'+w]=(np.r_[n,m]/np.sqrt(2.),lex)
        data.append((g,p,t,fs,s,e,v))
    return data

def models_for(data):
    base=[];adapt=[];choice=[]
    for i,p in enumerate(co.NAMES):
        def subset(q):return [(v,fs[i]) for g,part,t,fs,s,e,v in data if part in (q,q+'_unknown')]
        x,y=subset('fit'),subset('cal');b,info=co.fit_views(x,y);base.append(b)
        w=('head','third','tail','second')[i]
        candidates=[fit(x,y,prefix+w,mode) for prefix in ('ord_','hmt_','joint_') for mode in ('native','hybrid')]
        m=max(candidates,key=lambda x:(x.valid,x.window,x.mode))
        # Cal comparison on exactly the same examples. No strength by held labels.
        adapt.append(m.read if m.valid>info['calibrated'] else b)
        choice.append(dict(factor=p,baseline=info['calibrated'],candidate=m.valid,selected=m.window+':'+m.mode if m.valid>info['calibrated'] else 'stage11_fusion'))
    return base,adapt,choice

# Fixed disjoint utterance families. Source identity supervision only, never order labels.
EVENTS=(
 ('The pump starts','Pump activation occurs','The pump is switched on','A pump begins operating','The pump starts running','The pump begins its cycle','The hydraulic pump starts','A pumping unit switches on'),
 ('The valve closes','Valve closure occurs','The valve shuts','The valve has closed','A valve is shut','The shutoff valve closes','A gate valve shuts','The flow valve stops flow'),
 ('The lamp lights','Lamp illumination begins','The lamp turns on','A lamp is lit','The lamp glows','The indicator lamp illuminates','The warning lamp shines','A light comes on'),
 ('The bell rings','Bell ringing begins','The bell sounds','A bell is rung','The bell makes a sound','The alarm bell rings','The service bell chimes','A chime sounds'),
 ('The motor stops','Motor shutdown occurs','The motor halts','A motor is stopped','The motor stops running','The drive motor comes to a halt','The electric motor stops','The rotor halts'),
 ('The gauge falls','Gauge reading decreases','The gauge drops','A gauge reading falls','The gauge shows a decline','The pressure gauge drops','The gauge reading sinks','A dial reading decreases'))
UNKNOWN=('An owl sits on a branch','A cloud moves overhead','The witness takes notes','A leaf floats downstream','A musician plays a flute','An empty envelope lies open')
def event_feature(c,t):
    ids=c.encode_text(t);x=c.compute_stimulus_vec64(ids).detach().float().cpu().numpy()
    a,h=observed(c,ids);assert c.last_temporal_report['mode']=='normal'
    l=lex_features(t,ids)
    return unit(x),unit(np.r_[unit(x),unit(h.mean(0))]),unit(np.r_[np.sqrt(.5)*unit(x),np.sqrt(.5)*l]),unit(np.r_[.5*unit(x),.5*unit(h.mean(0)),np.sqrt(.5)*l])

def arrivals(c,seed,mem,fp):
    cache={t:event_feature(c,t) for ts in EVENTS for t in ts}
    cache.update({t:event_feature(c,t) for t in UNKNOWN})
    arms={}
    for i,name in enumerate(('stock','stock_hmt','hybrid_stock','hybrid_hmt')):
        fitrows=[(k,cache[t][i]) for k,ts in enumerate(EVENTS) for t in ts[:3]]
        calrows=[(k,cache[t][i]) for k,ts in enumerate(EVENTS) for t in ts[3:5]]+[(None,cache[t][i]) for t in UNKNOWN[:3]]
        m=Identity(fitrows,calrows);ct=Counter();idt=Counter()
        for k,ts in enumerate(EVENTS):
            for t in ts[5:]:
                pred=m.read(cache[t][i]);idt['correct' if pred==k else 'refused' if pred is None else 'wrong']+=1
        for t in UNKNOWN[3:]:idt['unknown_refused' if m.read(cache[t][i]) is None else 'unknown_admit']+=1
        # Ordered frame stream, no time label or wall clock enters the ledger.
        for n,(a,b) in enumerate(itertools.combinations(range(6),2)):
            ta=EVENTS[a][5+n%3];tb=EVENTS[b][5+(n+1)%3]
            for arm,frames,y in (('forward',((ta,),(tb,)),0),('reverse',((tb,),(ta,)),2),('coarrival',((ta,tb),),1),('missing',((ta,),),None),('duplicate',((ta,),(ta,),(tb,)),None)):
                ledger=ArrivalLedger()
                for frame in frames:ledger.advance([m.read(cache[t][i]) for t in frame])
                status,j=ledger.relation(a,b);f=co.retrieve(mem,'time',co.field(0,j)) if j is not None else None
                if f is None:j=None
                k='correct' if y is not None and y==j else 'wrong' if y is not None and j is not None else 'refused' if y is not None else 'unknown_admit' if j is not None else 'unknown_refused'
                ct[k]+=1;ct[arm+'_'+k]+=1
                fp.write(json.dumps(dict(seed=seed,track='arrival',arm=name,case=arm,group=n,status=status,outcome=k,returned=j))+'\n')
        arms[name]=dict(calibrated=m.calibrated,identity=dict(idt),arrival=dict(ct))
    return dict(observed_utterances=len(cache),arms=arms)

def run(seed,fp):
    c=make(seed)
    try:
        start=clock(c);data=data_for(c);owner,mem,fields,writes=co.acquire(data,seed);pin=owner.digest()
        base,adapt,choice=models_for(data);r={}
        for lane,models in (('stage11_fusion',base),('order_hmt_adaptive',adapt)):
            cs=Counter();details={}
            for g,p,t,fs,s,e,v in data:
                if not p.startswith('held'):continue
                ys=[co.retrieve(mem,pred,m(v)) for pred,m in zip(co.NAMES,models)];ct=ro.score(ys,fs);cs.update(ct);details.setdefault(p,Counter()).update(ct);f=co.partial(ys)
                fp.write(json.dumps(dict(seed=seed,track='composition',arm=lane,group=g,partition=p,counts=dict(ct),returned=None if f is None else f.rows))+'\n')
            r[lane]=dict(counts=dict(cs),partitions={k:dict(v) for k,v in details.items()})
        a=arrivals(c,seed,mem,fp);assert owner.digest()==pin and clock(c)==start
        out=dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_observations=len(data),codec_events=sum(d[5] for d in data),writes=writes,choices=choice,composition=r,arrival=a,owner_unchanged=True,clock_unchanged=True)
        print(seed,'semantic',out,flush=True);return out
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
