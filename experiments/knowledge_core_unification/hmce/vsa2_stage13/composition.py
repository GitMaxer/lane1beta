"""Fit-supported differential branch geometry; disjoint threshold/cal/held."""
from collections import Counter
import json
import numpy as np
from ..vsa2_stage11 import composition as co,readout as ro
from ..vsa2_stage11.native import choose,labels
from ..vsa2_stage12 import physical_readout as pr
from ..vsa2_stage12.semantic import data_for,models_for
from ..vsa2_stage12.geometry import TypedCharts
from ..vsa2_stage8.physical import delta,pin
from .alignment import (margins,select,qualify_changes,mean_proposal,direction,install_direction,FactorCharts)

def run(s,data,owner,mem):
    p0=s.p0
    def retrieved(fs):return co.partial([co.retrieve(mem,p,f) for p,f in zip(co.NAMES,fs)])
    charts=FactorCharts(TypedCharts([(fs,v) for g,p,t,fs,ss,e,v in data if p=='fit']),co.AXES)
    zero=(0.,)*4
    def trial(d,arm,*,f=None,p=p0,angles=zero,train=False,stock=False):
        q=np.array(d[4].stock,dtype=float,copy=True);f=None if stock else retrieved(d[3]) if f is None else f
        x=charts.stimulus(q,f,angles);assert abs(float(np.linalg.norm(x)-np.linalg.norm(q)))<1e-8
        return s.trial([q,x,x,x],arm,d[0],p=p,train=train)
    fit=choose(data,'fit',8);xs=[];ys=[];proposals=[];fr=[]
    for d in fit:
        x,_,pn,r,_=trial(d,'comp:fit',train=True);xs.append(x);ys.append(labels(d[3]));proposals.append(pn);fr.append(r)
    models=ro.fit(xs,ys)
    def margin(x,y):
        return .5*(margins(models['mesh'],x['mesh'],y)+margins(models['spikes'],x['spikes'],y))
    fit_margins=[margin(x,y) for x,y in zip(xs,ys)]
    proposed=mean_proposal(p0,proposals)
    dirs=[direction(p0,proposed,k) for k in range(7)]
    # Probe every D1–D7, actual full trajectory; no hidden label selection.
    scores=np.zeros((7,4));supports=np.zeros((7,4),int);costs=np.zeros((7,4));effects=[]
    for k in range(7):
        p=install_direction(p0,[dirs[k]]);changes=[];effect=0.
        for j,d in enumerate(fit[:3]):
            a,*_=trial(d,f'comp:probe_D{k+1}',p=p)
            changes.append(margin(a,ys[j])-fit_margins[j]);effect+=float(np.linalg.norm(pr.vector(a)-pr.vector(xs[j])))
        for f in range(4):scores[k,f],supports[k,f],costs[k,f]=qualify_changes(changes,f)
        if effect<=1e-8:scores[k]=0
        effects.append(effect)
        print(s.seed,'differential D'+str(k+1),'semantic score',scores[k].tolist(),'effect',effect,flush=True)
    unused=set(range(7));assignment=[None]*7
    for f in sorted(range(4),key=lambda j:-scores[:,j].max()):
        if not unused:break
        k=max(unused,key=lambda k:(scores[k,f],-k))
        if scores[k,f]>0:assignment[k]=f;unused.remove(k)
    for k in unused:
        f=int(np.argmax(scores[k]))
        if scores[k,f]>0:assignment[k]=f
    # Fit-supported per-factor geometry directions, then joint cal gate.
    angle=[];angle_probe=[]
    for i in range(4):
        vals=[]
        for a in (-.18,.18):
            row=list(zero);row[i]=a;changes=[];effect=0.
            for j,d in enumerate(fit[:2]):
                x,*_=trial(d,f'comp:angle_probe_F{i}',angles=row)
                changes.append(margin(x,ys[j])-fit_margins[j]);effect+=float(np.linalg.norm(pr.vector(x)-pr.vector(xs[j])))
            v,n,cost=qualify_changes(changes,i);vals.append(dict(angle=a,score=v if effect>1e-8 else 0.,support=n,cost=cost,effect=effect))
        best=max(vals,key=lambda v:(v['score'],-abs(v['angle']),v['angle']))
        angle.append(best['angle'] if best['score']>0 else 0.);angle_probe.append(vals)
    print(s.seed,'fit assignment',assignment,'angles',angle,'native proposal',delta(p0,proposed),flush=True)
    def routed(f,shift=0):
        active=set(i for i,ax in enumerate(co.AXES) if f is not None and any(row[0] in ax for row in f.rows))
        ds=[dirs[k] for k,i in enumerate(assignment) if i in active]
        return install_direction(p0,ds,shift=shift)
    full=next(retrieved(d[3]) for d in fit);pd=routed(full);sh=routed(full,1)
    # verify matched mass/norm and unmodified synapses as a physical control
    for (a,w),(b,v),(c,u) in zip(p0,pd,sh):
        assert np.isclose(float((b-a).norm()),float((c-a).norm()),rtol=1e-5,atol=1e-7)
        assert pin(((a,w),))!=pin(((b,v),)) or float((b-a).norm())==0
        assert torch_equal(w,v) and torch_equal(w,u)
    # Native proposal-derived donor is diagnostic; p0 stock anchor always.
    ca=choose(data,'cal',12);unknown=[d for d in data if d[1]=='cal_unknown'][:4]
    calA=ca[:6]+unknown[:2];calB=ca[6:]+unknown[2:];cal_a=[]
    for d in calA:
        x,*_=trial(d,'comp:threshold_cal');cal_a.append((x,labels(d[3])))
    th,cv,choices=ro.calibrate(models,cal_a)
    def decode(x):return ro.decode(models,th,choices,x,mem)
    arms=('stock','geometry','differential','joint','rotated','native_proposal')
    def how(name,f):
        if name=='native_proposal':return proposed,zero
        if name=='geometry':return p0,angle
        if name in ('differential','joint','rotated'):
            return routed(f,int(name=='rotated')),angle if name!='differential' else zero
        return p0,zero
    def panel(group,lane,names):
        baseline={};out={}
        for name in names:
            ct=Counter();ag=Counter();effect=0.;dg=0.;positive=0
            for d,f in group:
                p,a=how(name,f)
                x,*_=trial(d,lane+':'+name,p=p,angles=a,f=f,stock=f is None)
                y=labels(d[3]);q=margin(x,y);v=pr.vector(x)
                if name=='stock':baseline[d[0]]=(q,v)
                else:
                    b,w=baseline[d[0]];z=float((q-b).sum());positive+=z>1e-8;dg+=z;effect+=float(np.linalg.norm(v-w))
                read=decode(x);cc=ro.score(read['selected'],d[3]);aa=ro.score(read['agreement'],d[3]);ct.update(cc);ag.update(aa)
                s.fp.write(json.dumps(dict(seed=s.seed,track='readout',lane=lane,arm=name,group=d[0],counts=dict(cc),agreement=dict(aa),returned=None if co.partial(read['selected']) is None else co.partial(read['selected']).rows))+'\n')
            s.fp.flush();out[name]=dict(correct=ct['correct'],wrong=ct['wrong'],unknown_admit=ct['unknown_admit'],refused=ct['refused'],complete=ct['complete_correct'],counts=dict(ct),agreement=dict(ag),effect=effect,margin_delta=dg,positive_groups=int(positive),exposures=len(group))
            print(s.seed,lane,name,{k:out[name][k] for k in ('correct','wrong','unknown_admit','complete','effect','margin_delta','positive_groups')},flush=True)
        return out
    cal=panel([(d,retrieved(d[3])) for d in calB],'comp_cal',arms[:4])
    policy=select(cal)
    # Held groups deliberately avoid the eight Stage12 native held references.
    prior={d[0] for d in choose(data,'held_new',8)}
    # deterministic, balanced greedy over remaining independent source combinations
    avail=[d for d in data if d[1]!='held_new' or d[0] not in prior]
    ref=choose(avail,'held_new',6)+[d for d in data if d[1]=='held_unknown'][2:4]
    refids={d[0] for d in ref}
    held=panel([(d,retrieved(d[3])) for d in ref],'comp_held',arms)
    # Native sensor candidates, choose by admission only; no held truth to select.
    _,models_sensor,_=models_for(data);text=[]
    for d in avail:
        if d[1]!='held_new' or d[0] in refids:continue
        fields=[co.retrieve(mem,p,m(d[-1])) for p,m in zip(co.NAMES,models_sensor)]
        f=co.partial(fields)
        if f is not None:text.append((d,f))
        if len(text)==4:break
    text += [(d,None) for d in ref if d[1]=='held_unknown']
    textheld=panel(text,'text_held',('stock','joint','rotated'))
    # Retention is exact across unrelated physical input, not long-term learning.
    t=s.c.compute_stimulus_vec64(s.c.encode_text('Unrelated mineral crystals lie below a riverbed.'))
    _,_,after,_,_=s.trial([t]*3,'comp:retention','unrelated',p=pd)
    assert pin(after)==pin(pd)
    return dict(native_fit_calls=sum(x['native_calls'] for x in fr),native_fit_nonzero=sum(x['native_nonzero'] for x in fr),native_proposal_delta=delta(p0,proposed),
                assignment=assignment,branch_scores=scores.tolist(),branch_support=supports.tolist(),branch_cost=costs.tolist(),branch_effects=effects,
                angles=angle,angle_probe=angle_probe,threshold_cal=cv,choices=choices,cal=cal,selected_policy=policy,
                held=held,text_held=textheld,matched_direction_delta=delta(p0,pd),matched_rotate_delta=delta(p0,sh),
                fit_exposures=8,ref_held_exposures=len(ref),text_held_exposures=len(text),retention_exact=True),pd,sh

def torch_equal(a,b):
    import torch
    return torch.equal(a,b)
