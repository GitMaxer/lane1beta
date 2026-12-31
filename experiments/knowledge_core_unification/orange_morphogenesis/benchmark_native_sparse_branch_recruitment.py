"""M247 prospective physical correction through fixed 14 branch chart:
full, top4, fixed2, top4 equal-power, random4, source-mispaired4. Exactly
same 256D chart weights, common zero-field prefix and frozen cue/Theta.
Same offline observed true future teacher; measure actual delivered
rich L2 input dose, source sparsity, changed physical spikes and Mesh.
No hardware power or language claim.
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
    chart=PhysicalBranchChart(seed+225031);rng=np.random.default_rng(seed+247000)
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
    V=m['bases']['reliable']
    try:
        # m['selected'] was drawn without any held target or outcome.
        for i in m['selected'][:4]:
            a=(m['pred'][i]-m['base'][i])@V;s=(m['sham'][i]-m['base'][i])@V;t=(m['target'][i]-m['base'][i])@V
            top4=np.argsort(-abs(a),kind='stable')[:4];s4=sparse(a,top4)
            s2=sparse(a,[0,1]);m4=s4*np.linalg.norm(a)/max(np.linalg.norm(s4),1e-12)
            r4=sparse(a,rng.choice(14,4,replace=False));ss=sparse(s,np.argsort(-abs(s),kind='stable')[:4]);ss*=np.linalg.norm(s4)/max(np.linalg.norm(ss),1e-12)
            fields={'full':a,'sparse4':s4,'fixed2':s2,'equal_power4':m4,'random4':r4,'source_mispaired4':ss,'teacher':t};outputs={};doses={}
            for mode,z in fields.items():
                restore();pre,_=collect(16);assert same(pre,prefix)
                img=[physical_image(c.dendrite) for c in columns];install(z);assert all(equal_image(x,physical_image(c.dendrite)) for x,c in zip(img,columns))
                outputs[mode],doses[mode]=collect(32)
            restore();pre,_=collect(16);assert same(pre,prefix);install(s4);rerun,dose=collect(32);assert same(rerun,outputs['sparse4']) and dose==doses['sparse4']
            d=metric(null,outputs['teacher']);row={}
            for k,z in fields.items():
                if k=='teacher':continue
                row[k]=dict(**metric(outputs[k],outputs['teacher']),dose=doses[k],active=int(np.count_nonzero(z)),numeric_mse=float(np.mean((m['base'][i]+z@V.T-m['target'][i])**2)),response_from_zero=not np.array_equal(outputs[k][0],null[0]))
            row['zero']=dict(**d,dose=dose0,active=0,numeric_mse=float(np.mean((m['base'][i]-m['target'][i])**2)),response_from_zero=False)
            cases.append(dict(arms=row,teacher_spikes_differ=not np.array_equal(outputs['teacher'][0],null[0]),exact_reference=True))
            print(seed,len(cases),{k:(v['branch_mse'],v['dose']) for k,v in row.items()},flush=True)
        return dict(seed=seed,tested=len(cases),clipped=clipped,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,exact_common_prefix=True,rollback_exact=True,cases=cases)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(217101,217111,217121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        m=chart_models(seed,X,Y,B,G);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,m);results.append(r)
        finally:core.close()
        result=dict(scope='native branch-chart full/sparse actual held physical correction, exact shared cue/Theta/prefix, actual delivered input L2 dose, offline true observed teacher, no hardware power or semantic proof',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)
