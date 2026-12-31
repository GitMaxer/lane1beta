"""M129 physical-CAL qualified reuse of rich segments in WISDM six-wave capacity stress.
Known witnessed chart selector, not automatic categories. Once current
base null-energy is exhausted, freeze base; allocate a zero-initial
256 residual segment for each new wave, at most five segments.
Old narrow route unchanged, only active extra segment receives drive.
Matched duplicate vs temporal source predicted view. No Mesh readout.
"""
import argparse,json
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import numpy as np
import torch
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_lowrank_wisdm_capacity import fit_chart
from .local_dendritic_intervention import Receiver,interaction,unit
from .branch_local_credit import measured_voltage
from .compact_chart_guard import CompactChartGuard,structural_chart_guard
from .chart_span_guard import span_inputs
from .protected_branch_solve import fit_protected_branch
from .layered_dendrite import grow_native

@torch.no_grad()
def episode(rec,tree,cue,x,ticks=16):
    rec.trees[1]=tree;rec.reset();before=rec.theta();s=[];m=[];q=torch.from_numpy((12.*unit(cue)).astype(np.float32))[None,:]
    for i in range(ticks):
        gates=[t.step(v,sp) for t,v,sp in zip(rec.trees,(q,x),rec.spikes)];rec.spikes=[p.step(.8*g,rec.zero,rec.zero).s for p,g in zip(rec.pools,gates)]
        f=rec.mesh.integrate(torch.stack(rec.spikes),torch.tensor([.5,.5]),None,i);s.append(torch.stack(rec.spikes).numpy().copy());m.append(f.activity.numpy().copy())
    assert before==rec.theta();return np.stack(s),np.stack(m)

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));fit=u[:12];cal=u[12:20];train=u[20:28];held=u[28:32];codes=list(PHRASES);rng.shuffle(codes);waves=[codes[i:i+3] for i in range(0,len(codes),3)]
    fitted={c:fit_chart(c,cache,fit,cal,256) for c in codes};charts={c:v[0] for c,v in fitted.items()};chart_cal={c:v[1] for c,v in fitted.items()};cues={c:unit(np.asarray(feature(n.views(tuple(n.ids(PHRASES[c]))),'position_map'))) for c in codes};rows={}
    for c in codes:
        rows[c]={}
        for part,people in (('train',train),('held',held)):
            pairs=[]
            for person in people:
                x=cache[person,c]['signature'][0];y=cache[person,c]['signature'][1]
                pairs.append(dict(cue=cues[c],bound=charts[c].predict(x),teacher=y,code=c,source=person))
            rows[c][part]=pairs
    first=[q for c in waves[0] for q in rows[c]['train']];scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in first],.90));scale2=max(1e-12,float(np.quantile([np.linalg.norm(q['bound']) for q in first],.90)));rngseed=seed+118000
    def enc(c,z,mode):
        if mode=='reuse_raw':return z
        rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:activity:{c}'.encode()).digest()[:8],'little'));return np.asarray(z)[rand.permutation(256)]*rand.choice((-1.,1.),size=256)
    def aff(q,z):return torch.from_numpy((12.*interaction(q['cue'],z,field_scale=scale)).astype(np.float32))[None,:]
    def extra(q,mode):
        z=q['bound'];v=unit(enc(q['code'],z,mode));a=6.*min(np.linalg.norm(z)/scale2,1.);return torch.cat((aff(q,z),torch.from_numpy((a*v).astype(np.float32))[None,:]),dim=1)
    def capacity(g,xs):
        ratios=[];free=sum(len(ix)-q.shape[0] for ix,_,q,_,_ in g.parts)
        for x in xs:
            a=b=0.
            for ix,_,q,_,_ in g.parts:
                v=x[0,ix].double();d=v-q.T@(q@v);a+=float(d@d);b+=float(v@v)
            ratios.append(a/max(b,1e-12))
        return float(np.mean(ratios)),free
    def segment_guard(d,seen,mode,source):
        if not seen:return CompactChartGuard(d,[torch.zeros((1,576))],source_pin=source,protected_prefix=320)
        actual=[extra(q,mode) for c in seen for q in rows[c]['train']]
        exact=[torch.cat((torch.zeros((1,256),dtype=torch.float64),x),dim=1) for x in span_inputs([charts[c] for c in seen],256,lambda c,z:enc(c.goal,z,mode),dtype=torch.float64,amplitude=6.)]
        return CompactChartGuard(d,actual+exact,source_pin=source,protected_prefix=320,basis_inputs=exact)
    teacher=Receiver(256,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(256/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    for c in codes:
        for q in rows[c]['train']+rows[c]['held']:q['target']=measured_voltage(t,aff(q,q['teacher']))
    truth={c:[episode(teacher,t,q['cue'],aff(q,q['teacher'])) for q in rows[c]['held']] for c in codes};physical=16*len(held)*len(codes);local=(len(train)+len(held))*len(codes);results={}
    for mode in ('always_new','reuse','cal_reuse'):
        rec=Receiver(256,rngseed);base=rec.trees[1];seen=[];base_seen=[];last={};track=[];banks={};routes={};bank_seen={};growth_started=False
        for j,wave in enumerate(waves):
            new=[q for c in wave for q in rows[c]['train']];xs=[aff(q,q['bound']) for q in new];ys=[q['target'] for q in new];source=f'{seed}:{j}:{mode}'
            old=[aff(q,q['bound']) for c in base_seen for q in rows[c]['train']]
            guard=structural_chart_guard(base,old,[charts[c] for c in base_seen],lambda c,z:z,source_pin=source) if base_seen else CompactChartGuard(base,[torch.zeros_like(xs[0])],source_pin=source)
            ratio,free=capacity(guard,xs);grow=mode!='fixed' and (growth_started or (bool(base_seen) and (ratio<.10 or free<=25)))
            allocated=False;reused=False;chosen=None;seg_ratio=None;seg_free=None;cal_audit=None
            if grow:
                growth_started=True;xx=[extra(q,mode) for q in new];candidates=[]
                if mode in ('reuse','cal_reuse'):
                    for k,d in banks.items():
                        g=segment_guard(d,bank_seen[k],mode,source);rr,ff=capacity(g,xx)
                        if rr>=.10 and ff>25:candidates.append((rr,ff,k,g))
                if mode=='cal_reuse' and candidates:
                    # Same independent TRAIN participants held out of every
                    # candidate trial; no actual benchmark HELD involved.
                    cal_people=set(train[-2:]);fi=[i for i,q in enumerate(new) if q['source'] not in cal_people];ci=[i for i,q in enumerate(new) if q['source'] in cal_people]
                    def trial(d0,old_sources):
                        nonlocal local
                        d1=deepcopy(d0);gg=segment_guard(d1,old_sources,mode,source)
                        f0=fit_protected_branch(d1,[xx[i] for i in fi],[ys[i] for i in fi],gg,expected_source=source);local+=f0['local_evals']
                        score=float(np.mean([float((measured_voltage(d1,xx[i])-ys[i]).square().mean()) for i in ci]));local+=len(ci)
                        return score
                    fresh=grow_native(base,seed+119000+j);fresh_score=trial(fresh,[])
                    scores=[]
                    for rr,ff,k,gg in candidates:
                        v=trial(banks[k],bank_seen[k]);scores.append((v,rr,ff,k,gg))
                    acceptable=[z for z in scores if z[0]<=1.10*fresh_score+1e-12]
                    cal_audit=dict(fit_people=len(train)-len(cal_people),cal_people=len(cal_people),new_cal=fresh_score,candidate_cal=[dict(segment=k,score=v,ratio=rr) for v,rr,ff,k,gg in scores],accepted=bool(acceptable))
                    candidates=[(rr,ff,k,gg) for v,rr,ff,k,gg in sorted(acceptable,key=lambda z:(z[0],-z[1],z[3]))[:1]]
                if candidates:
                    seg_ratio,seg_free,chosen,g=max(candidates,key=lambda v:(v[0],v[1],-v[2]));d=banks[chosen];reused=True
                else:
                    if len(banks)>=5:raise AssertionError('predeclared bounded growth budget exceeded')
                    chosen=j;d=grow_native(base,seed+119000+j);g=segment_guard(d,[],mode,source);seg_ratio,seg_free=capacity(g,xx);bank_seen[chosen]=[];allocated=True
                f=fit_protected_branch(d,xx,ys,g,expected_source=source);local+=f['local_evals']
                assert torch.equal(d.w_syn[:,:320],base.w_syn);banks[chosen]=d;bank_seen[chosen]+=wave
                for c in wave:routes[c]=chosen
            else:
                f=fit_protected_branch(base,xs,ys,guard,expected_source=source);local+=f['local_evals'];base_seen+=wave
                for c in wave:routes[c]=None
            exact=0;total=0;volts=[];hamming=[]
            for c in seen+wave:
                route=routes[c];d=base if route is None else banks[route];qrows=rows[c]['held']
                def x(q):return aff(q,q['bound']) if route is None else extra(q,mode)
                pred=[episode(rec,d,q['cue'],x(q)) for q in qrows];physical+=16*len(pred);s=np.stack([z[0] for z in pred]);m=np.stack([z[1] for z in pred]);dig=(sha256(s.tobytes()).hexdigest(),sha256(m.tobytes()).hexdigest())
                if c in seen:exact+=int(dig==last[c]);total+=1
                last[c]=dig
                if c in wave:
                    volts.extend(float((measured_voltage(d,x(q))-q['target']).square().mean()) for q in qrows);local+=len(qrows);hamming.append(float(np.mean(s!=np.stack([z[0] for z in truth[c]]))))
            track.append(dict(wave=j,seen=len(seen),growth=grow,allocated=allocated,reused=reused,selected_segment=chosen,segment_null=seg_ratio,segment_free=seg_free,cal_audit=cal_audit,segments=len(banks),allocated_rich_slots=256*(1+len(banks)),active_rich_slots=256*(2 if grow else 1),free_base_slots=free,base_null_mean=ratio,old_domain_trace_exact=exact,old_domains=total,new_held_voltage_mse=float(np.mean(volts)),new_held_spike_hamming=float(np.mean(hamming)),fit=f));seen+=wave
        results[mode]=track
    return dict(seed=seed,width=256,physical_ticks=physical,local_branch_ticks=local,chart_cal=chart_cal,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (118101,118121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        checkpoint=dict(scope='raw base, independent participant TRAIN CAL compares reuse vs fresh segment local physical error, fixed 10% budget, no held decision',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out);checkpoint['complete']=False
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(checkpoint,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
    result=dict(scope='raw base, independent participant TRAIN CAL compares reuse vs fresh segment local physical error, fixed 10% budget, no held decision',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out);result['complete']=True
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
