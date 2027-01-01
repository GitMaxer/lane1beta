"""Native Wave20 causal geometry, branch specialization and compositional recovery."""
import argparse,json,random
from pathlib import Path
from collections import Counter
import numpy as np,torch
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage8.physical import param,install,pin,delta,counts,serial
from ..vsa2_stage8.event_credit import scope as capture,commit as native_commit
from ..vsa2_stage11.native import choose,labels
from ..vsa2_stage11 import composition as co,readout as ro
from ...hkb.lattice import Field
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ..vsa2_stage3.native_input import ROOT
from .semantic import make,data_for
from .geometry import TypedCharts,choose_angle
from . import efficacy,physical_readout as pr,challenge

def select_transfer(before,after,branches):
    # The original Wave20 guarded commit runs on the actual owner. Export
    # only fit-qualified row proposals; reset full owner before reuse.
    out=[];changed=Counter()
    for (a,w),(b,v) in zip(before,after,strict=True):
        x=a.clone();z=w.clone()
        for k in branches:
            x[:,k]=b[:,k];z[k]=v[k]
            if not torch.equal(a[:,k],x[:,k]) or not torch.equal(w[k],z[k]):changed[str(k)]+=1
        other=[k for k in range(7) if k not in branches]
        assert torch.equal(a[:,other],x[:,other]) and torch.equal(w[other],z[other])
        out.append((x,z))
    return tuple(out),dict(changed)

def attenuate(p,k):
    out=[]
    for a,w in p:
        x=a.clone();x[:,k]*=.8;out.append((x,w.clone()))
    return tuple(out)

def run(seed,fp,source,generate=True):
    c=make(seed)
    try:
        data=data_for(c);owner,mem,fields,writes=co.acquire(data,seed);ownerpin=owner.digest()
        def recovered(fs):return co.partial([co.retrieve(mem,p,f) for p,f in zip(co.NAMES,fs)])
        charts=TypedCharts([(fs,v) for g,p,t,fs,s,e,v in data if p=='fit'])
        readonly(c);base=c.export_runtime_state();w0=c.moe_cortex.synaptic_mesh.recurrent_connection_weights.clone();p0=param(c)
        start=clock(c);basepin=efficacy.owner_pin(c);rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        def reset(w=w0,p=p0):
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            assert efficacy.owner_pin(c)==basepin and clock(c)==start
            c.moe_cortex.synaptic_mesh.recurrent_connection_weights.copy_(w);install(c,p);assert pin(param(c))==pin(p)
        ticks=0
        def trial(d,f,arm,*,angle=0.,p=p0,branches=(),train=False):
            nonlocal ticks
            reset(p=p);q=np.array(d[4].stock,dtype=float,copy=True);x=charts.stimulus(q,f,angle)
            assert abs(float(np.linalg.norm(x)-np.linalg.norm(q)))<1e-8
            authorized=bool(train and branches)
            with capture(c,'stock',authorize_commit=authorized) as es:
                for k in range(4):c._single_tick_cortical_step(torch.as_tensor(q if k==0 else x,dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
            assert len(es)==4 and clock(c)==tuple(t+4 for t in start) and pin(param(c))==pin(p) and torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w0)
            proposals=native_commit(c,es) if authorized else []
            pnext,changed=select_transfer(p,param(c),branches) if authorized else (p,{})
            summary=dict(ticks=4,native_commit_calls=len(proposals),native_commit_nonzero=sum(x['native_update']>0 for x in proposals),branch_updates=changed,selected_delta=delta(p,pnext),counts=counts(es))
            fp.write(json.dumps(dict(seed=seed,track='composition_physical',arm=arm,group=d[0],angle=angle,branches=list(branches),summary=summary,events=es,proposals=proposals),default=serial,allow_nan=False)+'\n');fp.flush();ticks+=4
            return pr.features(es),summary,pnext
        fit=choose(data,'fit',8);xs=[];ys=[]
        for d in fit:
            x,_,_=trial(d,recovered(d[3]),'fit');xs.append(x);ys.append(labels(d[3]))
        models=ro.fit(xs,ys)
        probes={}
        for k in range(7):
            probes[k]=[(j,trial(d,recovered(d[3]),f'attenuate_D{k+1}',p=attenuate(p0,k))[0]) for j,d in enumerate(fit[:4])]
            print(seed,'D'+str(k+1),'paired trajectory probes',len(probes[k]),flush=True)
        assignment,scores,support,effects=pr.assignments(xs,ys,probes)
        print(seed,'branch assignment',assignment,'effects',effects,'support',support,flush=True)
        ca=choose(data,'cal',12);unknown=[d for d in data if d[1]=='cal_unknown'][:4]
        calA=ca[:6]+unknown[:2];calB=ca[6:]+unknown[2:];cal_a=[];cal_b=[]
        for d in calA:
            x,_,_=trial(d,recovered(d[3]),'threshold_cal');cal_a.append((x,labels(d[3])))
        th,cv,choices=ro.calibrate(models,cal_a)
        for d in calB:
            x,_,_=trial(d,recovered(d[3]),'policy_cal');cal_b.append((x,d[3]))
        policy,safe=pr.select_policy(models,th,cal_b,mem)
        print(seed,'readout policy',policy,'cal safe',safe,flush=True)
        angle_metrics={}
        for angle in (0.,.25,-.25):
            ct=Counter();change=0.
            for d,(b,truth) in zip(calB,cal_b):
                a=b if not angle else trial(d,recovered(truth),'angle_cal',angle=angle)[0]
                ct.update(ro.score(pr.decode_policy(models,th,policy,a,mem),truth));change+=float(np.linalg.norm(pr.vector(a)-pr.vector(b)))
            angle_metrics[angle]=dict(correct=ct['correct'],wrong=ct['wrong']+ct['unknown_admit'],refused=ct['refused'],physical_delta=change,complete=ct['complete_correct'])
        angle=choose_angle(angle_metrics);print(seed,'geometry',angle,angle_metrics,flush=True)
        schedule=[]
        for i in range(4):
            for j in range(len(co.AXES[i])):
                d=next(d for d in fit if labels(d[3])[i]==j);schedule.append((i,d))
        training={};trained={}
        for arm in ('local','rotate'):
            p=p0;rs=[]
            for i,d in schedule:
                b=[k for k,v in enumerate(assignment) if v==i]
                if arm=='rotate':b=[(k+1)%7 for k in b]
                _,r,p=trial(d,co.retrieve(mem,co.NAMES[i],d[3][i]),'train_'+arm,p=p,branches=tuple(b),train=True,angle=angle);rs.append(r)
            trained[arm]=p;reset(p=p);xx=c.compute_stimulus_vec64(c.encode_text('An unrelated bird sits above a garden.'))
            with capture(c,'stock') as es:
                for _ in range(3):c._single_tick_cortical_step(xx,hippocampal_learning_override=False)
            ticks+=len(es);assert pin(param(c))==pin(p);fp.write(json.dumps(dict(seed=seed,track='distractor',arm=arm,events=es),default=serial,allow_nan=False)+'\n');fp.flush();reset(p=p)
            b=Counter()
            for r in rs:b.update(r['branch_updates'])
            training[arm]=dict(exposures=len(rs),native_commit_calls=sum(r['native_commit_calls'] for r in rs),native_commit_nonzero=sum(r['native_commit_nonzero'] for r in rs),branch_updates=dict(b),delta=delta(p,p0),retention_exact=True)
            print(seed,'training',arm,training[arm],flush=True)
        # Admission only, independent text source results, explicit reference
        # and vague controls are separate lanes (no comparison to truth to select).
        bygroup={d[0]:d for d in data};text=[]
        for line in open(source):
            a=json.loads(line)
            if a['seed']==seed and a['track']=='composition' and a['arm']=='order_hmt_adaptive' and a['returned'] is not None and len(text)<4:
                f=Field(tuple((i,l,tuple(w)) for i,l,w in a['returned']))
                d=bygroup[a['group']];fs=[Field(tuple(x for x in f.rows if x[0] in ax)) if any(x[0] in ax for x in f.rows) else None for ax in co.AXES];assert co.equal(recovered(fs),f);text.append((d,f))
        vague=[d for d in data if d[1]=='held_unknown'][:2]
        reference=[(d,recovered(d[3])) for d in choose(data,'held_new',8)]+[(d,None) for d in vague]
        text += [(d,None) for d in vague if d[0] not in {x[0][0] for x in text}]
        arms={}
        for lane,group in (('observed_reference',reference),('text_candidate',text)):
            methods=[('stock',0.,p0),('fixed',0.,p0),('geometry',angle,p0),('branch_local',angle,trained['local']),('branch_rotate',angle,trained['rotate'])]
            if lane=='text_candidate':methods=methods[1:]
            for name,a,p in methods:
                stat={k:Counter() for k in ('selected','agreement','policy')}
                for d,f in group:
                    x,_,_=trial(d,None if name=='stock' else f,lane+':'+name,p=p,angle=a)
                    out=ro.decode(models,th,choices,x,mem);out['policy']=pr.decode_policy(models,th,policy,x,mem)
                    for k in stat:
                        cc=ro.score(out[k],d[3]);stat[k].update(cc)
                        fp.write(json.dumps(dict(seed=seed,track='reverse_read',lane=lane,arm=name,mode=k,group=d[0],counts=dict(cc),returned=None if co.partial(out[k]) is None else co.partial(out[k]).rows))+'\n')
                arms[lane+':'+name]=dict(exposures=len(group),counts={k:dict(v) for k,v in stat.items()})
                print(seed,lane,name,dict(stat['policy']),flush=True)
        reset();assert owner.digest()==ownerpin and efficacy.owner_pin(c)==basepin
        result=dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_observations=len(data),owner_unchanged=True,rollback_exact=True,composition_ticks=ticks,branch_assignment=assignment,branch_scores=scores,branch_support=support,branch_effects=effects,threshold_cal=cv,policy=policy,policy_cal=safe,angle=angle,angle_cal={str(k):v for k,v in angle_metrics.items()},training=training,arms=arms)
        result['challenge']=challenge.run(c,seed,fp,reset,w0)
        if generate:
            from ..vsa2_stage11.speech import run as speech
            result['speech']=speech(c,reset,p0,trained['local'],trained['rotate'],seed,fp);reset()
        assert owner.digest()==ownerpin and efficacy.owner_pin(c)==basepin
        print(seed,'complete',ticks,result['challenge']['physical_ticks'],flush=True)
        return result
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--semantic-raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));p.add_argument('--no-generation',action='store_true');a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:res.append(run(seed,f,a.semantic_raw,not a.no_generation));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
