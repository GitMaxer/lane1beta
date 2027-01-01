"""Exact common Flat, content/slot controls, native proposal transfers, partial reads."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
import torch,numpy as np
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage8.physical import param,install,pin,delta,counts,serial
from ..vsa2_stage8.event_credit import scope as capture
from ..vsa2_stage10.factors import views
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ...hkb.lattice import Field
from . import composition as co,readout as ro
from .credit import margin_scope,branch_probe,commit_joint

def choose(data,part,n):
    pool=[x for x in data if x[1]==part];out=[];seen=set();combos=set()
    for _ in range(n):
        d=max((d for d in pool if tuple(f.rows for f in d[3]) not in combos),key=lambda d:len({(i,f.rows[0][0]) for i,f in enumerate(d[3])}-seen))
        out.append(d);combos.add(tuple(f.rows for f in d[3]));seen.update((i,f.rows[0][0]) for i,f in enumerate(d[3]))
    return out

def labels(fs):return [co.AXES[i].index(f.rows[0][0]) if f is not None else -1 for i,f in enumerate(fs)]

def run(seed,fp,source,generate=True):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        data=[]
        for g,p,t,fs in co.corpus():
            s,e,v=views(c,t);data.append((g,p,t,fs,s,e,v))
        owner,mem,fields,writes=co.acquire(data,seed);ownerpin=owner.digest()
        def recovered(fs):return co.partial([co.retrieve(mem,p,f) for p,f in zip(co.NAMES,fs)])
        readonly(c);base=c.export_runtime_state();m=c.moe_cortex.synaptic_mesh;w0=m.recurrent_connection_weights.clone();p0=param(c)
        digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
        start=clock(c);basepin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();python_rng=random.getstate()
        def reset(w=w0,p=p0):
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(python_rng)
            assert digest()==basepin and clock(c)==start
            c.moe_cortex.synaptic_mesh.recurrent_connection_weights.copy_(w);install(c,p)
            assert pin(param(c))==pin(p)
        ticks=0
        def trial(s,f,arm,g,*,w=w0,p=p0,mode='stock',probe=False,train=None,branches=()):
            nonlocal ticks
            reset(w,p);q=np.array(s.stock,dtype=float,copy=True);x=q
            if f is not None:
                z=code(f)
                if arm=='gram_sham':
                    R,_,_=compile_sham(q.reshape(1,64),seed+11);x=interact(q,R@z,.50)
                    assert abs(float(x@q-interact(q,z,.50)@q))<1e-8
                else:x=interact(q,z,.50)
            with margin_scope(c,mode,authorize_commit=bool(train)) as ms:
                with branch_probe(c,probe) as cs:
                    with capture(c,'stock',authorize_commit=bool(train)) as es:
                        for k in range(4):
                            c._single_tick_cortical_step(torch.as_tensor(q if k==0 else x,dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
            assert len(es)==len(ms)==4 and clock(c)==(start[0]+4,start[1]+4)
            assert torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w) and pin(param(c))==pin(p)
            a,b=commit_joint(c,ms,es,branches,sham=train=='rotate') if train else (dict(updates=0,delta=0.,receipts=0),[])
            wn=c.moe_cortex.synaptic_mesh.recurrent_connection_weights.clone();pn=param(c)
            branches0=[d['branch'].detach().cpu().numpy() for e in es[1:] for d in e['dend']]
            feat=dict(dendrite=np.concatenate([d.ravel() for d in branches0]),mesh=np.concatenate([e['mesh'].cpu().numpy().ravel() for e in es[1:]]),spikes=np.concatenate([e['spikes'].cpu().numpy().ravel() for e in es[1:]]),**{f'D{i+1}':np.concatenate([d[...,i].ravel() for d in branches0]) for i in range(7)})
            r=dict(ticks=4,near_cells=sum(int(v['near'].sum()) for v in ms),near_ticks=sum(v['eligible'] for v in ms),dose=sum(v['dose'] for v in ms),mass_error=max(v['mass_error'] for v in ms),contact_changes=sum(v['contacts'] for v in ms),winner_changes=sum(v['source_change'] for v in ms),cf_l2=sum(v['l2'] for v in ms),recurrent=a,dendritic_updates=sum(v['alpha_delta']+v['synapse_delta']>0 for v in b),branch_updates={str(k):sum(k in v['branches'] and v['alpha_delta']+v['synapse_delta']>0 for v in b) for k in range(7)},counts=counts(es))
            raw=[{k:(vars(v) if k=='sample' and v is not None else v) for k,v in x.items()} for x in ms]
            fp.write(json.dumps(dict(seed=seed,track='native',arm=arm,group=g,summary=r,events=es,mesh=raw,branch_proposals=b,branch_probe=cs),default=serial,allow_nan=False)+'\n');fp.flush();ticks+=4
            return feat,r,wn,pn,np.mean(cs,axis=0) if cs else np.zeros(7)
        fit=choose(data,'fit',8);assert len({(i,f.rows[0][0]) for d in fit for i,f in enumerate(d[3])})==11
        feats=[];ys=[];causal=[]
        for g,_,_,fs,s,_,_ in fit:
            x,r,_,_,a=trial(s,recovered(fs),'fit',g,probe=True);feats.append(x);ys.append(labels(fs));causal.append(a)
        assignment,scores,sensitivity=ro.branch_assign(feats,ys,causal)
        print(seed,'branch assignment',assignment,'sensitivity',sensitivity,flush=True)
        models=ro.fit(feats,ys);cal=[]
        for g,_,_,fs,s,_,_ in choose(data,'cal',6)+[d for d in data if d[1]=='cal_unknown'][:2]:
            x,*_=trial(s,recovered(fs),'cal',g);cal.append((x,labels(fs)))
        thresholds,calcounts,choices=ro.calibrate(models,cal)
        training={};trained={}
        # One distinct witnessed fit exposure per factor state. Training uses
        # only local real residuals: fact gives stimulus and branch destination,
        # not desired spikes or inference targets.
        schedule=[]
        for i in range(4):
            for j in range(len(co.AXES[i])):
                d=next(d for d in fit if labels(d[3])[i]==j);schedule.append((i,j,d))
        for tr in ('local','rotate'):
            w=w0;p=p0;rs=[]
            for i,j,d in schedule:
                g,_,_,fs,s,_,_=d;b=[k for k,z in enumerate(assignment) if z==i]
                if tr=='rotate':b=[(k+1)%7 for k in b]
                _,r,w,p,_=trial(s,co.retrieve(mem,co.NAMES[i],fs[i]),'train_'+tr,g+':'+str(i),w=w,p=p,train=tr,branches=b);rs.append(r)
            trained[tr]=(w,p)
            reset(w,p);xx=c.compute_stimulus_vec64(c.encode_text('An unrelated bird sits above a garden.'))
            with capture(c,'stock') as es:
                for _ in range(3):c._single_tick_cortical_step(xx,hippocampal_learning_override=False)
            ticks+=len(es);assert torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w) and pin(param(c))==pin(p)
            fp.write(json.dumps(dict(seed=seed,track='distractor',arm=tr,events=es),default=serial,allow_nan=False)+'\n');fp.flush()
            reset(w,p)
            training[tr]=dict(exposures=len(rs),native_recurrent_updates=sum(r['recurrent']['updates'] for r in rs),recurrent_receipts=sum(r['recurrent']['receipts'] for r in rs),recurrent_delta=float((w-w0).norm()),dendritic_delta=delta(p,p0),branch_updates={str(k):sum(r['branch_updates'][str(k)] for r in rs) for k in range(7)},dendritic_updates=sum(r['dendritic_updates'] for r in rs),retention_exact=True)
            print(seed,'training',tr,training[tr],flush=True)
        # Admission-only selection, not held correctness. Source receipts from
        # earlier separately run actual input codec; repin exact HKB candidate.
        bygroup={d[0]:d for d in data};chosen=[];available=Counter()
        for line in open(source):
            a=json.loads(line)
            if a['seed']!=seed or a['track']!='composition' or a['arm'] not in ('multiview_text','witness_assisted') or a['returned'] is None:continue
            lane=a['arm'];available[lane]+=1
            if sum(z[0]==lane for z in chosen)>=2:continue
            d=bygroup[a['group']];f=Field(tuple((i,l,tuple(w)) for i,l,w in a['returned']))
            fs=[]
            for i,ax in enumerate(co.AXES):
                r=tuple(x for x in f.rows if x[0] in ax);fs.append(Field(r) if r else None)
            assert co.equal(recovered(fs),f);chosen.append((lane,d,f))
        for d in choose(data,'held_new',2):chosen.append(('observed_reference',d,recovered(d[3])))
        arms={}
        for lane in ('multiview_text','witness_assisted','observed_reference'):
            group=[(d,f) for l,d,f in chosen if l==lane]
            if not group:continue
            for arm,mode,w,p in (('stock','stock',w0,p0),('content','stock',w0,p0),('margin','margin',w0,p0),('slot_sham','slot_sham',w0,p0),('gram_sham','stock',w0,p0),('recurrent_local','stock',trained['local'][0],p0),('recurrent_rotate','stock',trained['rotate'][0],p0),('branch_local','stock',w0,trained['local'][1]),('branch_rotate','stock',w0,trained['rotate'][1])):
                stats={};rs=[]
                for d,f in group:
                    g,_,_,fs,s,_,_=d;x,r,_,_,_=trial(s,None if arm=='stock' else f,arm,g+':'+lane,w=w,p=p,mode=mode);rs.append(r)
                    decoded=ro.decode(models,thresholds,choices,x,mem)
                    for k,ys0 in decoded.items():
                        ct=ro.score(ys0,fs);stats.setdefault(k,Counter()).update(ct);rr=co.partial(ys0)
                        fp.write(json.dumps(dict(seed=seed,track='reverse_read',lane=lane,arm=arm,mode=k,group=g,counts=dict(ct),returned=None if rr is None else rr.rows))+'\n')
                arms[lane+':'+arm]=dict(exposures=len(group),near_ticks=sum(r['near_ticks'] for r in rs),near_cells=sum(r['near_cells'] for r in rs),dose=sum(r['dose'] for r in rs),cf_l2=sum(r['cf_l2'] for r in rs),winner_changes=sum(r['winner_changes'] for r in rs),max_mass_error=max(r['mass_error'] for r in rs),readout={k:dict(v) for k,v in stats.items()})
                print(seed,lane,arm,'near',arms[lane+':'+arm]['near_ticks'],'winner_changes',arms[lane+':'+arm]['winner_changes'],'selected',stats['selected'],'agreement',stats['agreement'],flush=True)
        reset();assert owner.digest()==ownerpin and digest()==basepin
        result=dict(seed=seed,runtime=runtime_package_sha256(ROOT),physical_ticks=ticks,owner_unchanged=True,rollback_exact=True,assignment=assignment,assignment_scores=scores,causal_sensitivity=sensitivity,calibration=calcounts,readout_choices=choices,fit_exposures=len(fit),calibration_exposures=len(cal),source_observations=len(data),available=dict(available),selected=dict(Counter(l for l,d,f in chosen)),training=training,arms=arms)
        if generate:
            from .speech import run as speech
            result['speech']=speech(c,reset,p0,trained['local'][1],trained['rotate'][1],seed,fp);reset()
        return result
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--semantic-raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));p.add_argument('--no-generation',action='store_true');a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f,a.semantic_raw,not a.no_generation));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
