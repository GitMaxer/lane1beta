"""M254: CAL-only sparse branch abstention on independent native organisms.
Teacher-null/active measured only in offline CAL and HELD audit. Runtime
uses predicted top4 norm only; choose gate out of fixed CAL quantiles. On
HELD compare same-norm full/random/source sham and report delivered dose.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_native_reliable_branch_chart import chart_models
from .physical_branch_chart import PhysicalBranchChart
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,m):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns;assert len(columns)==2
    chart=PhysicalBranchChart(seed+225031);rng=np.random.default_rng(seed+254000)
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+225131+k,gain=2.)
        chart.configure(d,k,norm=1.25);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns]
    cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone();warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def theta():return [(pin(c.dendrite.w_syn),pin(c.dendrite.mask),pin(c.dendrite.alpha)) for c in columns]
    fixed=theta()
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
        core.moe_cortex.capture_zone_afferents=True
    ticks=0;clipped=0
    def install(z):
        nonlocal clipped
        field=chart.encode(np.asarray(z));n=float(np.linalg.norm(field));clipped+=int(n>m['fit_bound'])
        for c in columns:
            d=c.dendrite;f=torch.as_tensor(field,dtype=d.w_syn.dtype,device=d.w_syn.device);d.set_rich(f,absent=n<=1e-12);d.gain=max(1e-8,2.*min(n/max(m['fit_bound'],1e-12),1.))
        assert theta()==fixed
    def collect(n):
        nonlocal ticks
        s=[];r=[];v=[];dose=0.
        for _ in range(n):
            out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            s.append(out.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());r.append(out.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
            f=out.zone_event_frames[0];ff=f.zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert theta()==fixed
        return (np.stack(s),np.stack(r),np.stack(v)),dose
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metric(x,t):return dict(branch_mse=float(np.mean((x[2]-t[2])**2)),mesh_mse=float(np.mean((x[1]-t[1])**2)),spike_hamming=float(np.mean(x[0]!=t[0])))
    restore();prefix,_=collect(16);null,dose0=collect(32);cases=[]
    def sparse(z,ix):
        a=np.zeros_like(z);a[ix]=z[ix];return a
    V=m['bases']['reliable'];cal=[];held=[]
    try:
        # CAL and HELD actor-disjoint selection made before physical results.
        for part,ids in [('cal',m['cal_selected']),('held',m['held_selected'])]:
            for i in ids:
                a=(m['pred'][i]-m['base'][i])@V;s=(m['sham'][i]-m['base'][i])@V;t=(m['target'][i]-m['base'][i])@V
                top4=np.argsort(-abs(a),kind='stable')[:4];s4=sparse(a,top4);norm=float(np.linalg.norm(s4));
                def match(z):return z*norm/max(np.linalg.norm(z),1e-12)
                fields={'sparse4':s4,'teacher':t}
                if part=='held':fields.update(full= a,full_matched=match(a),random_matched=match(sparse(a,rng.choice(14,4,replace=False))),source_mispaired_matched=match(sparse(s,np.argsort(-abs(s),kind='stable')[:4])))
                outputs={};doses={}
                for mode,z in fields.items():
                    restore();pre,_=collect(16);assert same(pre,prefix)
                    img=[physical_image(c.dendrite) for c in columns];install(z);assert all(equal_image(x,physical_image(c.dendrite)) for x,c in zip(img,columns))
                    outputs[mode],doses[mode]=collect(32)
                restore();pre,_=collect(16);assert same(pre,prefix);install(s4);rerun,dose=collect(32);assert same(rerun,outputs['sparse4']) and dose==doses['sparse4']
                row={k:dict(**metric(outputs[k],outputs['teacher']),dose=doses[k],active=int(np.count_nonzero(z)),numeric_mse=float(np.mean((m['base'][i]+z@V.T-m['target'][i])**2)),response_from_zero=not np.array_equal(outputs[k][0],null[0])) for k,z in fields.items() if k!='teacher'}
                row['zero']=dict(**metric(null,outputs['teacher']),dose=dose0,active=0,numeric_mse=float(np.mean((m['base'][i]-m['target'][i])**2)),response_from_zero=False)
                rec=dict(arms=row,teacher_spikes_differ=not np.array_equal(outputs['teacher'][0],null[0]),exact_reference=True,norm=norm)
                (cal if part=='cal' else held).append(rec);print(seed,part,len(cal if part=='cal' else held),rec['teacher_spikes_differ'],norm,flush=True)
        # Fixed transparent CAL objective; group-balanced active/null response
        # error, with null false spike penalty. Missing class -> no admission.
        def chosen(q,threshold):return q['arms']['sparse4' if q['norm']>=threshold else 'zero']
        def score(threshold):
            active=[q for q in cal if q['teacher_spikes_differ']];silent=[q for q in cal if not q['teacher_spikes_differ']]
            if not active or not silent:return float('inf')
            # Both classes equal weights; null penalty in same spike units.
            return .5*np.mean([chosen(q,threshold)['spike_hamming'] for q in active])+.5*np.mean([chosen(q,threshold)['spike_hamming'] for q in silent])
        thresholds=[0.]+[float(x) for x in np.quantile([q['norm'] for q in cal],[.25,.5,.75])]+[float(np.nextafter(max(q['norm'] for q in cal),np.inf))]
        scores=[score(x) for x in thresholds];idx=min(range(len(scores)),key=lambda j:(scores[j],j));admitted=bool(np.isfinite(scores[idx]) and scores[idx]<scores[0]-1e-12 and sum(q['teacher_spikes_differ'] for q in cal)>=2 and sum(not q['teacher_spikes_differ'] for q in cal)>=2);threshold=thresholds[idx] if admitted else 0.
        for q in held:q['arms']['adaptive']=chosen(q,threshold).copy();q['gate_open']=q['norm']>=threshold
        cases=held
        return dict(seed=seed,tested=len(cases),cal=cal,cal_thresholds=thresholds,cal_scores=[float(x) if np.isfinite(x) else None for x in scores],threshold=threshold,gate_admitted=admitted,clipped=clipped,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,exact_common_prefix=True,rollback_exact=True,cases=cases)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(254101,254111,254121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        m=chart_models(seed,X,Y,B,G);rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
        def choose(groups):
            seen=set();out=[]
            for i in np.random.default_rng(seed+254111).permutation(np.flatnonzero(np.isin(G,groups))):
                if G[i] in seen:continue
                seen.add(G[i]);out.append(i)
                if len(out)==8:break
            return out
        m['cal_selected']=choose(groups[int(.6*n):int(.8*n)]);m['held_selected']=choose(groups[int(.8*n):]);assert len(m['cal_selected'])==len(m['held_selected'])==8
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,m);results.append(r)
        finally:core.close()
        result=dict(scope='CAL-only prior predicted norm abstention on actual source prospective physical branch chart; independent actor HELD, same-norm full/random/source shams with actual delivered dose, no semantic or energy claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)
