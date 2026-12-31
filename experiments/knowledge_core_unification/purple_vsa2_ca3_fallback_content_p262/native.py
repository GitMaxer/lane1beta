import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,test_rows
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def vec(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).astype(float)
def h(x):return sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()
def stats(rows,key,phase=False):
    selected=[r for r in rows if (phase or r['pos']==0)]
    labels=sorted(set(r['pos'] if phase else r['label'] for r in selected))
    index={k:i for i,k in enumerate(labels)}
    train=[r for r in selected if not r['held'] and r['values'].get(key) is not None and np.linalg.norm(r['values'][key])>1e-12]
    test=[r for r in selected if r['held']]
    train_all=sum(not r['held'] for r in selected)
    if not train:return dict(train_total=train_all,held_total=len(test),available_train=0,available_held=0,rank=0,effective_rank=0,nearest_train=0,nearest_held=0,ridge_train=0,ridge_held=0)
    X=np.stack([r['values'][key] for r in train]);X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12);L=np.array([index[r['pos'] if phase else r['label']] for r in train]);Y=np.eye(len(labels))[L]
    sig=np.linalg.svd(X,compute_uv=False);ev=sig**2;eff=float(ev.sum()**2/max(float(ev@ev),1e-12));centres=np.zeros((len(labels),X.shape[1]));present=np.unique(L)
    for i in present:
        m=X[L==i].mean(0);centres[i]=m/max(np.linalg.norm(m),1e-12)
    C=X.T@np.linalg.solve(X@X.T+.1*np.eye(len(X)),Y)
    G=X@X.T;same=[float(G[i,j]) for i in range(len(X)) for j in range(i) if L[i]==L[j]];different=[float(G[i,j]) for i in range(len(X)) for j in range(i) if L[i]!=L[j]]
    def evaluate(rr):
        available=nearest=ridge=0
        for r in rr:
            v=r['values'].get(key)
            if v is None or np.linalg.norm(v)<=1e-12:continue
            available+=1;v=v/np.linalg.norm(v);target=index[r['pos'] if phase else r['label']]
            near=centres@v;rrr=v@C;unavailable=[k for k in range(len(labels)) if k not in present];near[unavailable]=-np.inf;rrr[unavailable]=-np.inf
            nearest+=int(int(near.argmax())==target and (len(present)==1 or np.sort(near)[-1]-np.sort(near)[-2]>1e-10));ridge+=int(int(rrr.argmax())==target and (len(present)==1 or np.sort(rrr)[-1]-np.sort(rrr)[-2]>1e-10))
        return available,nearest,ridge
    a,b,c=evaluate(train);d,e,f=evaluate(test)
    return dict(train_total=train_all,held_total=len(test),available_train=a,available_held=d,rank=int(np.sum(sig>1e-7*sig.max())),effective_rank=eff,nearest_train=b,nearest_held=e,ridge_train=c,ridge_held=f,classes_fit=len(present),min_within=min(same) if same else None,max_between=max(different) if different else None)
def ccp(rows,key):
    # Cross-condition generalization of each binary factor, independent held
    # forms in the *other* context. No target class/answer added to native.
    factor={'red':(0,0),'blue':(0,1),'green':(1,0),'yellow':(1,1)}
    allrows=[r for r in rows if r['pos']==0 and r['label'] in factor]
    def normal(r):
        v=r['values'].get(key)
        return None if v is None or np.linalg.norm(v)<=1e-12 else v/np.linalg.norm(v)
    out={}
    for axis,name in [(0,'temperature'),(1,'moisture')]:
        differences=[];scores=[]
        for ctx in (0,1):
            fit=[r for r in allrows if not r['held'] and factor[r['label']][1-axis]==ctx and normal(r) is not None]
            held=[r for r in allrows if r['held'] and factor[r['label']][1-axis]!=ctx]
            L=np.array([factor[r['label']][axis] for r in fit])
            if set(L)!=set((0,1)):
                scores.append(dict(fit=len(fit),held=len(held),available=sum(normal(r) is not None for r in held),correct=0,qualified=False));continue
            X=np.stack([normal(r) for r in fit]);Y=np.eye(2)[L];C=X.T@np.linalg.solve(X@X.T+.1*np.eye(len(X)),Y);delta=X[L==1].mean(0)-X[L==0].mean(0);differences.append(delta)
            correct=0;av=0
            for r in held:
                v=normal(r)
                if v is None:continue
                av+=1;z=v@C;correct+=int(abs(z[0]-z[1])>1e-10 and int(z.argmax())==factor[r['label']][axis])
            scores.append(dict(fit=len(fit),held=len(held),available=av,correct=correct,qualified=True))
        angle=None
        if len(differences)==2 and min(np.linalg.norm(d) for d in differences)>1e-12:angle=float(differences[0]@differences[1]/(np.linalg.norm(differences[0])*np.linalg.norm(differences[1])))
        out[name]=dict(directions=scores,fit_parallelism=angle)
    return out

def run(core,seed,torch,checkpoint,preflight=False):
    obj=torch.load(checkpoint,map_location='cpu',weights_only=False);assert obj['seed']==seed
    core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random'])
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    pin=digest();assert pin==obj['pin'];base=obj['state'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2]
    allrows=[(name,p,t,held) for name,group,held in [('old',OLD,False),('oldheld',OLD_HELD,True),('new',train,False),('newheld',held,True)] for p,t in group]
    if preflight:
        rows=[]
        for name,p,t,isheld in allrows:
            restore();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            with core.evaluation_context():
                poles=core.compute_clause_attractor_poles(p);q=core._decoder_query(poles[0],poles);ids=core.encode_text(p);content=core.clause_content_ids(ids)
                rows.append(dict(group=name,source=sha256(p.encode()).hexdigest(),target=t,query=h(vec(q)),poles=len(poles),indices=list(map(int,core.last_selected_ca3_pole_indices)),res=[float(x) for x in core.last_selected_ca3_pole_resonances],content=list(map(int,content))))
            assert clock==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));restore()
        return dict(seed=seed,pin=pin,source_rows=rows,new_query_unique=len(set(r['query'] for r in rows if r['group'] in ('new','newheld'))),physical_ticks=0,preflight=True)
    cls=type(core);orig=cls._language_token_distribution;data=[];active=None;raw_cache=None;ticks=0;raw_read_state_changes=0
    def hook(self,q,prefix,pos,*args,**kwargs):
        ret=orig(self,q,prefix,pos,*args,**kwargs)
        if self is not core or active is None:return ret
        ids,logits,out,l5=ret;loop=self.spiking_language_loop;assert len(ids)==len(logits)==50257
        name,p,t,held=active;presented=getattr(out,'presented_input',None);frames=tuple(out.zone_event_frames);live=bool(loop.last_spike_nonzero);vi={'raw_source':raw_cache.copy(),'query':vec(q),'presented':vec(presented) if isinstance(presented,torch.Tensor) else vec(q)}
        if live:
            f=vec(loop.decoder_input(loop.last_features));vi.update(features=f,pattern=f[:64],history=f[64:128],binding=f[128:384],population=f[384:512],rate=f[512:])
            if frames:
                mesh=[];spikes=[]
                for fr in frames:
                    mask=loop._final_zonal_source_mask(fr);mesh.append(vec(fr.mesh_activity*mask.to(fr.mesh_activity.dtype)));spikes.append(vec(fr.spikes_by_zone))
                vi['mesh']=np.mean(mesh,axis=0);vi['spikes']=np.mean(spikes,axis=0)
        data.append(dict(group=name,source=sha256(p.encode()).hexdigest(),label=t,held=held,pos=int(pos),event=live,actual_ticks=len(frames),values=vi,logit_sha=h(vec(logits)),target_rank=int((logits>logits[list(ids).index(self.eos_token_id if int(pos)>0 else self.encode_text(t)[0])]).sum())+1 if live else None,frames=[dict(tick=int(f.tick_id),source=h(vec(f.mesh_final_source)),raster=h(vec(f.spikes_by_zone))) for f in frames]));return ret
    cls._language_token_distribution=hook
    baseline=[]
    try:
        for active in allrows:
            name,p,t,isheld=active;restore();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));raw_cache=vec(core.compute_stimulus_vec64(core.encode_text(p)));assert clock==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));raw_read_state_changes+=int(digest()!=pin);restore();before=len(data);r=core.teacher_forced_likelihood(p,t,native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);assert len(data)>before
            print(seed,name,p[:20],[(a['pos'],a['event'],a['target_rank']) for a in data[before:]],flush=True)
    finally:active=None;cls._language_token_distribution=orig;restore()
    groups={k:test_rows(core,rr,torch) for k,rr in [('old',OLD),('oldheld',OLD_HELD),('new',train),('newheld',held)]}
    ticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for rows in groups.values() for q in rows);old_qualified=all(r["free_correct"] for r in groups["old"]+groups["oldheld"])
    keys=sorted({k for r in data for k in r['values']});out={}
    for k in keys:out[k]={'identity':stats(data,k),'phase':stats(data,k,True),'cross_condition':ccp(data,k)}
    restore();receipt=[{**{k:v for k,v in r.items() if k!='values'},'value_hashes':{k:h(v) for k,v in r['values'].items()}} for r in data]
    return dict(seed=seed,pin=pin,physical_ticks=ticks,raw_read_state_changes=raw_read_state_changes,rows=receipt,metrics=out,old_qualified=old_qualified,baseline={k:sum(r['free_correct'] for r in v) for k,v in groups.items()})
def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--local-checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
    assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();runtime=runtime_package_sha256(a.candidate_root);assert list(runtime)==json.loads(Path(__file__).with_name('candidate_runtime_sha.json').read_text())
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch,a.local_checkpoint,a.preflight);a.out.write_text(json.dumps(dict(scope='P262_fallback_content_alignment',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
