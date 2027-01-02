"""Experimental early versus late local tonic removal on actual NKB role windows.
No runtime source edits, writes to knowledge or learned weights. Same owner replay.
Partial/proportional/permutation controls match conditional total, not stock.
"""
from native_equal_dose import *
from comparator_observer import trace_step
from contextlib import contextmanager, ExitStack, nullcontext
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import RoleWindow
from ziwago.organism.evaluation_ownership import require_evaluation_access
from tonic_operating_point import partial_drive, apply
from role_prefix_bridge import observe as observer

MODES=('clock','observe','early_partial','early_proportional','early_permuted','late_partial')
FRACTION=.875

@contextmanager
def intervention(owner,rows,mode,seed):
    if mode not in MODES:raise ValueError('mode')
    with ExitStack() as stack:
        for z,col in enumerate(owner.moe_cortex.columns):
            tree,pyr=col.dendrite,col.pyr
            pending=[None]
            perm=torch.randperm(tree.n,generator=torch.Generator().manual_seed(seed+300+z))
            def tstep(*args,_old=tree.step,_tree=tree,_z=z,_p=pending,_perm=perm,**kw):
                raw=_old(*args,**kw);w=port._WINDOW.get()
                if not isinstance(w,RoleWindow) or w.session.owner is not owner:return raw
                require_evaluation_access(owner)
                if owner.learning_enabled or owner._evaluation_depth<=0 or w.session.mode!='CB':raise RuntimeError('not read-only CB')
                tick=int(owner.moe_cortex.global_clock_tick);elapsed=tick-w.start
                if not 1<=elapsed<=8 or _p[0] is not None:raise RuntimeError('clock/pending')
                ds=[v for v in w.delivered if v['tick']==tick and v['zone']==_z and v['dose']>0]
                if len(ds)>1:raise RuntimeError('ambiguous delivery')
                d=ds[0] if ds else None
                if d and not any(v['zone']==_z and v['role']==d['kind'] and v['record']==d['record'] and v['geometry']==d['geometry'] for v in w.readout):raise RuntimeError('unauthorized role')
                y=raw;target=raw;changed=bool(d and (mode.startswith('early_') or (mode=='late_partial' and elapsed>4)))
                if changed:
                    ap=kw.get('apical_potential',args[2] if len(args)>2 else None)
                    if ap is None:raise RuntimeError('missing actual apical')
                    target=partial_drive(_tree,ap,FRACTION);control=mode.split('_',1)[1]
                    y=apply(raw,target,_perm,control)
                    if (y.double().sum(-1)-target.double().sum(-1)).abs().max()>1e-5:raise RuntimeError('conditional dose mismatch')
                _p[0]=(tick,elapsed,_z,w.position,d['kind'] if d else None,d['record'] if d else None,changed,raw.clone(),target.clone(),y.clone(),int(_tree._last_on.sum()))
                return y
            def pstep(*args,_old=pyr.step,_p=pending,**kw):
                if _p[0] is None:return _old(*args,**kw)
                tick,elapsed,z,pos,role,record,changed,raw,target,y,plateau=_p[0];_p[0]=None
                out,h=trace_step(_old,*args,**kw)
                m=array(h['margin']);refr=array(h['refr']);down=array(h['down']);finite=array(h['finite']);supra=array(h['supra']);open_=finite&(refr<=0)&~down
                rows.append(dict(tick=tick,elapsed=elapsed,zone=z,pos=pos,role=role,record=record,changed=changed,raw=raw.detach().numpy().copy(),target=target.detach().numpy().copy(),y=y.detach().numpy().copy(),margin=m.copy(),open=open_.copy(),supra=supra.copy(),emitted=out.s.detach().numpy().copy(),plateau=plateau,energy=array(h['energy']).copy()))
                return out
            stack.enter_context(local_method(tree,'step',tstep));stack.enter_context(local_method(pyr,'step',pstep))
        yield

def row_sums(r):
    return {k:float(np.sum(r[k],dtype=np.float64)) for k in ('raw','target','y')}

def aggregate(rows):
    if not rows:return {}
    negatives=np.concatenate([-r['margin'][r['open']&(r['margin']<0)] for r in rows])
    return dict(slots=len(rows),authorized=sum(r['role'] is not None for r in rows),changed=sum(r['changed'] for r in rows),emitted=int(sum(r['emitted'].sum() for r in rows)),supra=int(sum(r['supra'].sum() for r in rows)),open=int(sum(r['open'].sum() for r in rows)),plateau=int(sum(r['plateau'] for r in rows)),raw_total=sum(row_sums(r)['raw'] for r in rows),applied_total=sum(row_sums(r)['y'] for r in rows),max_conditional_error=max(abs(row_sums(r)['target']-row_sums(r)['y']) for r in rows),median_negative_headroom=float(np.median(negatives)) if len(negatives) else None,negative_within_0_1=int((negatives<=.1).sum()),mean_energy=float(np.mean([r['energy'].mean() for r in rows])))

def compare(a,b):
    x={(r['tick'],r['zone'],r['pos']):r for r in a};y={(r['tick'],r['zone'],r['pos']):r for r in b};keys=sorted(x.keys()&y.keys());diff=[]
    for k in keys:
        u,v=x[k],y[k];sa,sb=row_sums(u),row_sums(v)
        diff.append(dict(tick=k[0],zone=k[1],elapsed=u['elapsed'],role_match=(u['role'],u['record'])==(v['role'],v['record']),mass_abs=abs(sa['y']-sb['y']),raw_supra=int(np.count_nonzero(u['supra']!=v['supra'])),spike_cells=int(np.count_nonzero(u['emitted']!=v['emitted'])),margin_max=float(np.max(abs(u['margin']-v['margin']))),applied_equal=np.array_equal(u['y'],v['y'])))
    first=next((d for d in diff if d['spike_cells']),None)
    prefix=[d for d in diff if first and d['tick']<=first['tick']]
    return dict(common=len(keys),unmatched=len(x.keys()^y.keys()),spike_cells=sum(d['spike_cells'] for d in diff),raw_supra_cells=sum(d['raw_supra'] for d in diff),first_spike=first,first_spike_prefix_mass_exact=bool(first and all(d['mass_abs']<=1e-5 for d in prefix)),prefix4_exact=all(d['applied_equal'] and d['margin_max']==0 and d['spike_cells']==0 for d in diff if d['elapsed']<=4),equal_mass_slots=sum(d['mass_abs']<=1e-5 for d in diff),max_mass_error=max((d['mass_abs'] for d in diff),default=0),timeline=diff)

def run(root,seed,panel='original'):
    if panel not in ('original','mirrored'):raise ValueError('panel')
    for n,h in ASSETS.items():
        if hashlib.sha256((root/'data/gpt2'/n).read_bytes()).hexdigest()!=h:raise RuntimeError('tokenizer pin')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    q=Flat(root,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True,ticks_per_token=4),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        loop=q.spiking_language_loop;loop.ensure_tokens(list(range(50257)));q.configure_online_learning(enabled=False)
        bank=NativeKnowledgeCore(2,Layout(width=512),seed=seed);hs=[]
        for parts in SOURCES:
            off=0;fields=[]
            for literal,n in zip(parts,bank.layout.roles,strict=True):
                v=torch.stack([q.get_vec64(t) for t in q.encode_text(literal)]).mean(0).detach().cpu().numpy();fields.append(v[off:off+n]);off+=n
            hs.append(HarmonicCode.from_fields(bank.layout,fields))
        for prompt,label in zip(PROMPTS,LABELS,strict=True):
            if set(q.encode_text(prompt))&set(q.encode_text(label)):raise RuntimeError('target leak')
            for token in q.encode_text(prompt)+q.encode_text(label):q.get_vec64(token)
        start=int(q.chemistry.tick);acq=[]
        for i,(prompt,label,h) in enumerate(zip(PROMPTS,LABELS,hs,strict=True)):
            pair=TokenizedDialogPair('blue-workpoint',q.encode_text(prompt),q.encode_text(label))
            with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
                stats=q.train_wave_with_neuromodulator_reward([pair],wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic','onset'))
            acq.append(s.learn_observed(f'page-{i}') if stats.get('spiking_token_updates',0)>0 else 'native_no_update')
        training=int(q.chemistry.tick)-start;q.life.cfg.ticks_per_token=8;q.moe_cortex.capture_zone_afferents=True;sha=bank.fingerprint();cases=[]
        if len(bank.pages)<2:raise RuntimeError('not acquired')
        view=CoordinateView(q,bank);p,j=bank.pages
        same=view.compose(*(view.address(p.key,r) for r in ROLES));mixed=view.compose(view.address(p.key,'object'),view.address(j.key,'relation'),view.address(p.key,'context'))
        pair=GenerationCase('role-workpoint','source_transport',PROMPTS[0],(LABELS[0],));pre=capture_native_checkpoint(q);allarms={}
        mirror=view.compose(view.address(j.key,'object'),view.address(p.key,'relation'),view.address(j.key,'context'))
        names_leases=[('same',same),('mixed',mixed)] if panel=='original' else [('mixed_a',mixed),('mixed_b',mirror)]
        for name,lease in names_leases:
            arms={}
            for mode in MODES:
                predictions=[];rows=[];orig=loop.predict
                def predict(out,token_ids,*a,**kw):
                    frames=tuple(map(physical_frame,out.zone_event_frames));logits=orig(out,token_ids,*a,**kw)
                    if list(token_ids)!=list(range(50257)) or logits.numel()!=50257:raise RuntimeError('full vocabulary')
                    predictions.append(dict(frames=frames,score=logits.detach().cpu().numpy().copy(),features=loop.last_features.detach().cpu().numpy().copy(),event=bool(loop.last_spike_nonzero)));return logits
                with causal_session(q,bank,view,lease,lease.h,arm='observe',prefix_observer=observer) as data:
                    with (nullcontext() if mode=='clock' else intervention(q,rows,mode,seed)),local_method(loop,'predict',predict):
                        result=run_native_generation_probe(q,[pair],max_tokens=2,max_physical_ticks=1000,max_seconds=180.,mesh_recovery_extra_windows=0,release_adaptation=False)
                if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=sha:raise RuntimeError('rollback leak')
                if len(data['windows'])!=len(predictions):raise RuntimeError('window mismatch')
                audits=[audit_window(w,pred,data['inputs'],data['records'][k]) for k,(w,pred) in enumerate(zip(data['windows'],predictions,strict=True))]
                arms[mode]=dict(data=data,result=result,predictions=predictions,audits=audits,rows=rows)
            a,b=arms['clock'],arms['observe']
            if a['data']['windows']!=b['data']['windows'] or a['data']['inputs']!=b['data']['inputs']:raise RuntimeError('observer changed physical state')
            for x,y in zip(a['predictions'],b['predictions'],strict=True):
                if x['frames']!=y['frames'] or not np.array_equal(x['score'],y['score']) or not np.array_equal(x['features'],y['features']):raise RuntimeError('observer changed readout')
            comps={}
            for u,v in [('early_partial','observe'),('early_proportional','observe'),('early_permuted','observe'),('late_partial','observe'),('early_partial','early_proportional'),('early_partial','early_permuted'),('early_partial','late_partial')]:
                x,y=arms[u],arms[v];c=compare(x['rows'],y['rows']);t=min(f.tick for f in x['predictions'][0]['frames'])-1
                if u=='late_partial' and not c['prefix4_exact']:raise RuntimeError('late prefix drift')
                comps[u+' vs '+v]=dict(phys=c,hkb=dose_match(x['audits'][0],y['audits'][0],t),mesh=mesh_delta(x['predictions'][0],y['predictions'][0],t),score=score_delta(x['predictions'][0],y['predictions'][0]))
            allarms[name]=arms
            cases.append(dict(lease=name,exact_noop=True,arms={m:dict(**public_arm(v),phys=aggregate(v['rows'])) for m,v in arms.items()},comparisons=comps))
        lease_contrast={}
        for m in MODES[1:]:
            x,y=(allarms[n][m] for n,_ in names_leases);t=min(f.tick for f in x['predictions'][0]['frames'])-1
            lease_contrast[m]=dict(phys=compare(x['rows'],y['rows']),mesh=mesh_delta(x['predictions'][0],y['predictions'][0],t),score=score_delta(x['predictions'][0],y['predictions'][0]),hkb=dose_match(x['audits'][0],y['audits'][0],t))
        return dict(seed=seed,panel=panel,training_ticks=training,physical_ticks=training+sum(a['physical_ticks'] for c in cases for a in c['arms'].values()),page_count=len(bank.pages),cases=cases,lease_contrast=lease_contrast,fraction=FRACTION,registered_vocab=50257,torch=torch.__version__,cuda=torch.cuda.is_available(),scope='actual Flat disposable owner, no qualification of receiver; conditional matched lower dose controls, not matched vs stock')
    finally:q.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--panel',choices=['original','mirrored'],default='original');a=p.parse_args();a.output.write_text(json.dumps(run(a.root,a.seed,a.panel),indent=2,allow_nan=False))
