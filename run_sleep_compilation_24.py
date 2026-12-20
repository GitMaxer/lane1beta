"""Paired immediate vs natural recovery. Same physical prefix, frozen selection/head.
No replay, weight learning, or chemistry reset. Sleep is requested, not forced awake.
"""
from run_invariant_23 import schedule, make, ROUTE, ROOT, ProcessPoolExecutor, np,torch,F,json,GROW,FIT
from run_state_coupled_21 import differences
from analyze_compilation_24 import features, oracle
from ziwago.scco.state_compilation import select_sources,receptor_reserve
from ziwago.scco.shadow_bridge import ShadowMesh
from ziwago.scco.language_probe import fit_linear,metrics
from replay_integration_06 import CFG,act
from analyze_invariant_23 import relations
from collections import Counter

SEEDS=(5209,5303)

def run(seed):
    torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.learning_enabled=False;c.life.training_active=False;c.scco_metabolic_mode='calcium'
    common=F.normalize(torch.cat((torch.zeros(60),torch.full((4,),.5))),dim=0);rows=schedule(seed)
    sp=[];ch=[];ticks=[];y=[];records=[];conditions=[];awake=[]
    def capture(o):
        for f in o.zone_event_frames:
            sp.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ch.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(int(f.tick_id))
    def present(rs):
        for k,gap,noise,cue,distractor in rs:
            begin=len(ticks);ph=[]
            for x in [cue]+([distractor if noise else torch.zeros(64)]*(gap//12))+[common]:
                o=c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE);capture(o);ph.append(c.chemistry.phase)
            y.append((k+1)%3);records.append((begin,len(ticks)));conditions.append((gap,int(noise)));awake.append(all(p=='awake' for p in ph))
    def state():
        a=c.chemistry.zone_atp.cpu().numpy();d=c.chemistry.zone_ado.cpu().numpy();return dict(tick=int(c.chemistry.tick),phase=c.chemistry.phase,atp=float(a.mean()),ado=float(d.mean()),release=float((a/(1+(d/.35)**2)).mean()))
    present(rows[:GROW+FIT]);assert all(awake);origin=c.export_runtime_state();n=len(ticks);initial=state();prefix=[a.copy() for a in (sp,ch,ticks,y,records,conditions,awake)];ret={};saved={};fit_heads={};source=None;graph_baseline=None
    for mode in ('immediate','sleep'):
        c.load_runtime_state(origin,remove_missing_attributes=True);assert differences(origin,c.export_runtime_state())==[]
        sp,ch,ticks,y,records,conditions,awake=[a.copy() for a in prefix];phases=[]
        if mode=='sleep':
            c.chemistry.request_sleep()
            for i in range(6000):
                capture(c.life.tick(c,torch.zeros(64)));phases.append(c.chemistry.phase)
                if c.chemistry.phase=='awake':break
        rest_end=len(ticks);after=state()
        if c.chemistry.phase=='awake':present(rows[GROW+FIT:])
        s=np.stack(sp);z=np.stack(ch);t=np.array(ticks);r=np.array(records);labels=np.array(y);assert np.all(np.diff(t)==1)
        qs=[act(a,b) for a,b in zip(t,z)];rs=np.stack([q.release for q in qs]);freeze=int(r[GROW-1,1]);plan=select_sources(s[:freeze],rs[:freeze],52,mode='variance');src=np.array(plan.sources);raw=s.reshape(len(s),-1)[:,src];zones=src//64
        if source is None:source=plan.sources
        else:assert plan.sources==source
        es,pz=plan.wiring(64,64);outputs={};scores={};graphs={};expression={}
        for name in ('raw','standard','reserve'):
            if name=='raw':b=raw
            else:
                qual=qs if name=='standard' else [receptor_reserve(q) for q in qs];m=ShadowMesh(CFG,es,stream_ids=('org',),start_tick=int(t[0]),population_zones=pz);b=np.stack([m.step(x[:,None,:],q,stream_ids=('org',)).activity[0,:52] for x,q in zip(s,qual)]);assert np.array_equal(b,oracle(raw,qual,zones))
            a,f=features(b,t,r);rel,g=relations(b,rs[:,zones]**.25,t,freeze,'multi');graphs[name]=g;outputs[name]=b;outputs[name+'_rel']=rel
            for kind,x in [('recency',f),('multi',np.concatenate([f,np.stack([rel[e-12:e].any(0) for _,e in r])],1))]:
                key=(name,kind);x=torch.tensor(x,dtype=torch.float32)
                if mode=='immediate':
                    tr=x[GROW:GROW+FIT];mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(.1);zz=torch.cat((((x-mu)/sd).clamp(-8,8),torch.ones(len(x),1)),1);w=fit_linear(zz[GROW:GROW+FIT],labels[GROW:GROW+FIT],3,steps=150,l2=.1);fit_heads[key]=(mu,sd,w,x[:GROW+FIT].clone())
                else:
                    mu,sd,w,train=fit_heads[key];assert torch.equal(x[:GROW+FIT],train);zz=torch.cat((((x-mu)/sd).clamp(-8,8),torch.ones(len(x),1)),1)
                if len(labels)>GROW+FIT:
                    p=zz[GROW+FIT:]@w;met=metrics(p,labels[GROW+FIT:]);met['correct']=int((p.argmax(1)==torch.tensor(labels[GROW+FIT:])).sum());scores[name+'_'+kind]=met
            expression[name]=dict(test_inputs=int(raw[rest_end:].sum()),test_outputs=int(b[rest_end:].sum()),same_tick=int((raw[rest_end:]&b[rest_end:]).sum()),relation_events_final=int(sum(rel[e-12:e].sum() for _,e in r[GROW+FIT:])))
        if graph_baseline is None:graph_baseline=graphs
        else:assert graphs==graph_baseline
        ret[mode]=dict(ticks=len(t),test_ticks=len(t)-rest_end,rest_ticks=rest_end-n,awake_at_boundary=after['phase']=='awake',test_awake=sum(awake[GROW+FIT:]),after=after,transitions=list(c.chemistry.phase_events),phase_counts=dict(Counter(phases)),scores=scores,expression=expression,release_test=float(rs[rest_end:].mean()) if rest_end<len(t) else None)
        saved[mode]=(s,z,t,r,labels,outputs);np.savez_compressed(ROOT/'results'/f'sleepcomp24_{seed}_{mode}.npz',spikes=s,zone_state=z,ticks=t,records=r,labels=labels,conditions=np.array(conditions),**outputs)
        print(seed,mode,ret[mode],flush=True)
    for a,b in zip(saved['immediate'][:3],saved['sleep'][:3]):assert np.array_equal(a[:n],b[:n])
    return dict(seed=seed,prefix_ticks=n,before=initial,sources=source,graphs=graph_baseline,exact_prefix=True,branches=ret)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as p:r=list(p.map(run,SEEDS))
    (ROOT/'results'/'sleep_compilation_24.json').write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False))
