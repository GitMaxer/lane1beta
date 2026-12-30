"""Prospective paired observation context alignment with actual native CPU writer.
Detached sensor classification, not factual recall or native owner learning.
All supervised labels excluded from route fit. Same persistent geometry budget,
same lesson chronology, common actual rounded update norm per event.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.spiking_language import _update_projector
SEEDS=(3343,3347,3359,3361)
WORLDS=('shared','random_response','unshared_sensor')
ARMS=('flat','factor','aligned','shared_shuffle','independent_shuffle','common_gauge')
S,D,V=16,96,7;EOS=6
DOSE=.055;TOL=2e-7;REL=3e-6
A_IDS=tuple(range(24));B_IDS=tuple(range(24,48));NOVEL_IDS=tuple(range(48,60))
CAL=48;REPEATS=4
def need(ok,msg):
    if not ok:raise ValueError(msg)
def unit(x):
    n=float(np.linalg.norm(x));need(np.isfinite(n)and n>1e-12,'finite nonzero source');return x/n
def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def orth(rng):
    q,_=np.linalg.qr(rng.standard_normal((S,S)));return q
def measure_map(reads,reference,offsets=(0,0,0,0)):
    # Only independently witnessed same-source paired sensory readings;
    # neither identity class nor answer IDs are present in this routine.
    need(reads.shape==(CAL,4,S)and reference.shape==(CAL,S),'fixed paired observation geometry')
    need(type(offsets)is tuple and len(offsets)==4 and all(type(o)is int and 0<=o<CAL for o in offsets),'fixed calibration pairing control')
    maps=[]
    for slot in range(4):
        x=reads[:,slot,:];Y=np.roll(reference,offsets[slot],axis=0);u,_,vt=np.linalg.svd(x.T@Y,full_matrices=False)
        maps.append(u@vt)
    out=np.stack(maps);need(np.max(np.abs(out@out.transpose(0,2,1)-np.eye(S)))<1e-12,'orthogonal map')
    return out
def sensory_world(seed,kind):
    rng=np.random.default_rng(seed);H=rng.standard_normal((6,S));maps=np.stack([orth(rng) for _ in range(4)])
    cal_z=np.stack([unit(v)for v in rng.standard_normal((CAL,S))])
    def sensor(z,slot,rng):
        r=orth(rng) if kind=='unshared_sensor' else maps[slot]
        return unit(z@r+.04*rng.standard_normal(S))
    reference=np.stack([unit(z+.04*rng.standard_normal(S))for z in cal_z])
    calibration=np.stack([np.stack([sensor(z,s,rng)for s in range(4)])for z in cal_z])
    aligned=measure_map(calibration,reference);shared=measure_map(calibration,reference,(17,17,17,17));independent=measure_map(calibration,reference,(7,17,29,37));gauge=orth(np.random.default_rng(seed+98401));common=aligned@gauge
    # No final raw entity/held observation participates in map fit.
    geom={'flat':np.stack([np.eye(S)]*4),'factor':np.stack([np.eye(S)]*4),'aligned':aligned,'shared_shuffle':shared,'independent_shuffle':independent,'common_gauge':common}
    z=np.stack([unit(v)for v in rng.standard_normal((60*4,S))]).reshape(60,4,S)
    labels=np.argmax(z@H.T,axis=-1) if kind!='random_response' else rng.integers(0,6,(60,4))
    # Actual separate reference observations used only for evaluation of geometry.
    raw=np.empty((60,4,6,S),np.float64);ref=np.empty((60,4,S),np.float64)
    for i in range(60):
        for slot in range(4):
            ref[i,slot]=unit(z[i,slot]+.04*rng.standard_normal(S))
            for w in range(6):raw[i,slot,w]=sensor(z[i,slot],slot,rng)
    init=torch.from_numpy(rng.standard_normal((D,V),dtype=np.float32)*.012)
    held_rng=np.random.default_rng(seed+98323);hz=np.stack([unit(v)for v in held_rng.standard_normal((CAL,S))]);hp=np.stack([np.stack([sensor(z,s,held_rng)for s in range(4)])for z in hz]);hr=np.stack([unit(z+.04*held_rng.standard_normal(S))for z in hz])
    return rng,geom,raw,ref,labels,init,hp,hr
def features(raw,maps,key,wrapper,pos,prefix,arm,wrong=False):
    i,slot=key;need(0<=i<60 and 0<=slot<4 and 0<=wrapper<6 and pos in (0,1) and ((pos==0 and prefix is None)or(pos==1 and type(prefix)is int and 0<=prefix<V)),'actual committed source/prefix')
    r=raw[i,slot,wrapper];effective=slot^1 if wrong else slot
    x=r@maps[effective]
    a=np.zeros(D,np.float64);a[:S]=x
    if arm=='flat':
        # Same dimensions and persistent matrix budget; no slot-selective block.
        # All copies share a fixed physical x, so no additional evidence.
        for k in range(4):a[16+16*k:32+16*k]=.25*x
    else:
        a[16+16*effective:32+16*effective]=.5*x
    a[80+pos]=1.25
    if pos:a[82+int(prefix)]=.35 # EOS idx 88; wrapper starts at90
    a[90+wrapper]=.15
    return np.ascontiguousarray(unit(a).astype(np.float32))
def candidate(W,x,e,budget):
    n=float(torch.linalg.vector_norm(torch.from_numpy(x).double())*torch.linalg.vector_norm(e.double()))
    if n<=1e-12 or not 0<budget/n<=.25:return None
    C=W.clone();raw,measured=_update_projector(C,torch.from_numpy(x),e,budget/n)
    actual=float(torch.linalg.vector_norm((C-W).double()))
    need(abs(actual-measured)<=TOL+REL*actual,'native rounded norm crosscheck')
    if abs(actual-budget)>TOL+REL*budget:return None
    return C,actual,measured,budget/n,raw
def evaluate(W,raw,geom,Y,keys,arm,observed,wrapper=4,wrong=False):
    rows=[]
    for key in keys:
        target=int(Y[key]);x=features(raw,geom,key,wrapper,0,None,arm,wrong)
        scores=torch.from_numpy(x)@W;winner=int(scores.argmax());w2=None;ssha=None
        if winner!=EOS:
            second=features(raw,geom,key,wrapper,1,winner,arm,wrong);s2=torch.from_numpy(second)@W;w2=int(s2.argmax());ssha=sha(s2.numpy())
        rows.append(dict(key=key,target=target,first=winner,second=w2,exact=winner==target and w2==EOS,first_score_sha=sha(scores.numpy()),second_score_sha=ssha,
            # Source identity is separate from sensor classification; wrong
            # source or unobserved (id,slot) cannot authorize a stored fact.
            fact_authority=key in observed and not wrong,scope='synthetic_diagnostic',source_swap=wrong,read_sha=sha(x)))
    return rows
def stats(rows):
    a={tuple(r['key'])for r in rows if r['exact']};return dict(n=len(rows),onset=sum(r['first']==r['target']for r in rows),exact=len(a),known_exact=sum(r['exact']and r['fact_authority']for r in rows),unknown_authority=sum(r['fact_authority']for r in rows),case_exact=tuple(sorted(a)))
def run(seed,kind,emit):
    rng,geom,raw,reference,Y,init,hp,hr=sensory_world(seed,kind)
    # Fix context cells independently of source and target; all identities in
    # each cohort otherwise seen, plus wholly new identities after A/B.
    holdA={(i,i//2%4)for i in A_IDS if i%3==0};holdB={(i,1+(i//2%3))for i in B_IDS if i%3==0}
    A=[(i,s)for i in A_IDS for s in range(4) if (i,s)not in holdA]
    B=[(i,s)for i in B_IDS for s in range(4) if (i,s)not in holdB]
    novel=[(i,s)for i in NOVEL_IDS for s in range(4)]
    panels={};arms={a:init.clone()for a in ARMS};observed=set();event=0;refusals=0;maxnorm=0
    # True held independent source-pair geometry (no target information).
    geo={}
    for arm,m in geom.items():
        cs=[]
        for i,s in novel:
            cs.append(float(unit(raw[i,s,4]@m[s])@reference[i,s]))
        cross=[];refcos=[]
        for i in range(CAL):
            v=[unit(hp[i,s]@m[s])for s in range(4)]
            refcos.extend(float(x@hr[i])for x in v)
            cross.extend(float(v[a]@v[b])for a in range(4)for b in range(a+1,4))
        geo[arm]=dict(mean=float(np.mean(cs)),minimum=float(np.min(cs)),positive=int(sum(c>0 for c in cs)),n=len(cs),map_sha=sha(m),cross_slot_mean=float(np.mean(cross)),cross_slot_gt08=int(sum(c>.8 for c in cross)),cross_slot_n=len(cross),independent_ref_mean=float(np.mean(refcos)))
    def panel(stage):
        result={}
        cohorts={'known_A':A,'known_B':B,'missing_A':sorted(holdA),'missing_B':sorted(holdB),'novel_identity':novel,'source_swap_A':A}
        for a,W in arms.items():
            result[a]={}
            for c,ks in cohorts.items():
                rows=evaluate(W,raw,geom[a],Y,ks,a,observed,wrong=c=='source_swap_A');result[a][c]=stats(rows)
                emit(dict(kind='panel',seed=seed,world=kind,stage=stage,arm=a,cohort=c,rows=rows))
        return result
    initial=panel('initial')
    for stage,ks in [('A',A),('B',B)]:
        for wave in range(REPEATS):
            for j in rng.permutation(len(ks)):
                key=ks[j];target=int(Y[key]);observed.add(key);w=wave%2 if stage=='A' else 2+wave%2
                for pos in (0,1):
                    prefix=None if not pos else target;t=target if not pos else EOS
                    prepared={}
                    for a,W in arms.items():
                        x=features(raw,geom[a],key,w,pos,prefix,a)
                        e=-(torch.from_numpy(x)@W).softmax(0);e[t]+=1
                        prepared[a]=(x,e)
                    trial=None
                    for k in range(16):
                        budget=DOSE/(2**k);q={}
                        for a,W in arms.items():
                            x,e=prepared[a];v=candidate(W,x,e,budget)
                            if v is None:break
                            q[a]=v
                        if len(q)==len(ARMS):trial=q;break
                    if trial is None:
                        refusals+=1;emit(dict(kind='refusal',seed=seed,world=kind,event=event,stage=stage,key=key,pos=pos));event+=1;continue
                    rec=[];ns=[]
                    for a,W in arms.items():
                        C,n,m,g,raw_norm=trial[a];x,e=prepared[a];ns.append(n)
                        rec.append(dict(arm=a,actual=n,writer_norm=m,gain=g,raw_norm=raw_norm,read_sha=sha(x),error_sha=sha(e.numpy()),before=sha(W.numpy()),after=sha(C.numpy())))
                        arms[a]=C
                    maxnorm=max(maxnorm,max(ns)-min(ns));emit(dict(kind='writer',seed=seed,world=kind,event=event,stage=stage,key=key,pos=pos,wrapper=w,target=t,budget=budget,reductions=k,arms=rec));event+=1
        panels[stage]=panel(stage)
    final=panels['B'];prior=panels['A'];ret={}
    for a in ARMS:
        aa=set(prior[a]['known_A']['case_exact']);bb=set(final[a]['known_A']['case_exact'])
        ret[a]=dict(initial=len(aa),retained=len(aa&bb),lost=len(aa-bb),newly_correct=len(bb-aa))
    # Drop exact case lists in compact output; raw stream retains all keys.
    def strip(v):
        return {a:{c:{k:n for k,n in d.items()if k!='case_exact'}for c,d in p.items()}for a,p in v.items()}
    return dict(seed=seed,world=kind,geometry=geo,event_count=event,refusals=refusals,max_pair_norm=maxnorm,A=strip(prior),B=strip(final),retention=ret,
        parameters=dict(feature_dims=D,projector_bytes=D*V*4,maps_bytes=4*S*S*8,calibration_observations=CAL*5,train_keys=(len(A),len(B)),held_cells=(len(holdA),len(holdB)),novel=len(novel)))
def test():
    _,g,raw,ref,Y,W,hp,hr=sensory_world(SEEDS[0],'shared')
    for a,m in g.items():need(np.max(np.abs(m@m.transpose(0,2,1)-np.eye(S)))<1e-12,'finite orthogonal map')
    x=features(raw,g['aligned'],(0,0),0,0,None,'aligned')
    need(np.array_equal(x,features(raw,g['aligned'],(0,0),0,0,None,'aligned')),'same source exact')
    need(not np.array_equal(x,features(raw,g['aligned'],(0,0),0,0,None,'aligned',True)),'wrong slot distinct')
    e=torch.tensor([1.,-1.,0.,0.,0.,0.,0.]);C,n,*_=candidate(W,x,e,DOSE);need(abs(n-DOSE)<TOL and not torch.equal(W,C),'actual writer')
    try:features(raw,g['aligned'],(0,0),0,1,None,'aligned')
    except ValueError:pass
    else:raise ValueError('missing actual prefix')
    r=evaluate(W,raw,g['aligned'],Y,[(0,0)],'aligned',set(),wrong=False);need(not r[0]['fact_authority'],'unknown fact')
    r=evaluate(W,raw,g['aligned'],Y,[(0,0)],'aligned',{(0,0)},wrong=True);need(not r[0]['fact_authority'],'swapped witness')
    a=g['aligned'];c=g['common_gauge'];for_a=np.stack([hp[0,s]@a[s] for s in range(4)]);for_c=np.stack([hp[0,s]@c[s]for s in range(4)]);need(np.max(np.abs(for_a@for_a.T-for_c@for_c.T))<1e-12,'common gauge preserves cross-slot geometry')
    return 8
def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');p.add_argument('--raw');a=p.parse_args()
    torch.set_num_threads(1);print('controls PASS',test(),file=sys.stderr)
    if a.test:return
    h=hashlib.sha256();n={};f=open(a.raw,'x')if a.raw else None
    def emit(x):
        b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();h.update(b);k=x['kind'];n[k]=n.get(k,0)+1
        if f:f.write(b.decode())
    try:
        r=[run(seed,w,emit)for w in WORLDS for seed in SEEDS]
        print(json.dumps(dict(results=r,raw_sha256=h.hexdigest(),raw_counts=n),sort_keys=True,allow_nan=False))
    finally:
        if f:f.close()
if __name__=='__main__':main()
