"""Real host delayed prefix task. Matched cues across conditions, distinct fit/test.
No target given to host or shadow. Continuous within condition, no episode resets."""
from run_state_coupled_21 import make,ROUTE,dataset,probe,ROOT,ProcessPoolExecutor,np,torch,F,json
from replay_integration_06 import CFG,wiring,act
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.shadow_bridge import ShadowMesh
from ziwago.scco.state_retention import RecencyBank
CONDITIONS=((0,'blank'),(24,'blank'),(24,'distractor'),(48,'blank'),(48,'distractor'))
SEEDS=(4409,4513)
N_GROW=12;N_FIT=18;N_TEST=18

def capture(job):
    seed,gap,mode=job;torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.training_active=False
    tr,te=dataset(seed);rows=tr[:N_GROW+N_FIT]+te[:N_TEST];common=F.normalize(torch.cat((torch.zeros(60),torch.full((4,),.5))),dim=0)
    gen=torch.Generator().manual_seed(seed+122);distractors=[F.normalize(torch.rand(64,generator=gen),dim=0) for _ in rows]
    sp=[];ch=[];native=[];ticks=[];y=[];records=[];awake=[]
    for i,(k,cue) in enumerate(rows):
        begin=len(ticks);phases=[]
        for x in [cue]+([torch.zeros(64) if mode=='blank' else distractors[i]]*(gap//12))+[common]:
            o=c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE);phases.append(c.chemistry.phase)
            for f in o.zone_event_frames:
                sp.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ch.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(int(f.tick_id));native.append(f.mesh_activity.mean(0).cpu().numpy().copy())
        y.append((k+1)%3);records.append((begin,len(ticks)));awake.append(all(p=='awake' for p in phases))
    sp=np.stack(sp);ch=np.stack(ch);native=np.stack(native);ticks=np.array(ticks);y=np.array(y);assert np.all(np.diff(ticks)==1)
    transitions=list(c.chemistry.phase_events);print(seed,gap,mode,'host ticks',len(ticks),'awake',sum(awake),'transitions',transitions,flush=True)
    np.savez_compressed(ROOT/'results'/f'retention22_{seed}_{gap}_{mode}.npz',spikes=sp,zone_state=ch,ticks=ticks,host=native,labels=y,records=np.array(records),awake=np.array(awake),transitions=json.dumps(transitions))
    return len(ticks)

def analyze(job,verify=False):
    seed,gap,mode=job;torch.set_num_threads(1);path=ROOT/'results'/f'retention22_{seed}_{gap}_{mode}.npz'
    with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    ticks,sp,ch,host,y,records,awake=[data[k] for k in ('ticks','spikes','zone_state','host','labels','records','awake')]
    edges=[e for e in wiring(3.) if e.target<52];start=int(ticks[0]);fixed=ShadowMesh(CFG,edges,stream_ids=('org',),start_tick=start)
    sem=AdaptiveMesh(CFG,edges,adaptive=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25),stream_ids=('org',),start_tick=start)
    freeze=int(records[N_GROW-1,1]);a=[];b=[];digest=None
    for j,(t,s,z) in enumerate(zip(ticks,sp,ch)):
        if j==freeze:digest=sem.graph_digest()
        q=act(t,z);a.append(fixed.step(s[:,None,:],q,stream_ids=('org',)).activity[0].copy());b.append(sem.step(s[:,None,:],q,stream_ids=('org',),learn=j<freeze).activity[0].copy())
    a=np.stack(a);b=np.stack(b);assert np.array_equal(a,b*np.r_[np.ones(52,dtype=np.uint8),np.zeros(12,dtype=np.uint8)]) and sem.graph_digest()==digest
    streams={'zone':sp.reshape(len(sp),-1),'native_mesh':host,'fixed52':a[:,:52],'sem':b};scores={};tridx=np.arange(N_GROW,N_GROW+N_FIT);teidx=np.arange(N_GROW+N_FIT,len(y));banks={}
    def evaluate(x):
        x=torch.tensor(x,dtype=torch.float32);f={'y':torch.tensor(y[tridx]),'x':x[tridx]};t={'y':torch.tensor(y[teidx]),'x':x[teidx]};return probe(f,t,'x')
    for key,s in streams.items():
        scores[key]={}
        for name,xx in [('last_cue',np.stack([s[e-12:e].reshape(-1) for _,e in records])),('full_prefix',np.stack([s[i:e].reshape(-1) for i,e in records]))]:scores[key][name]=evaluate(xx)
        if key=='native_mesh':continue
        bank=RecencyBank(s.shape[1],start_tick=start);out=np.stack([bank.step(int(t),frame) for t,frame in zip(ticks,s)]);banks[key+'_recency']=out
        # Independent vectorized last-event oracle, including stale expiry.
        last=np.maximum.accumulate(np.where(s!=0,ticks[:,None],-1),axis=0);age=ticks[:,None]-last
        oracle=np.stack([(last>=start)&(age>=lo)&(age<hi) for lo,hi in ((0,12),(12,36),(36,72))],axis=1)
        assert np.array_equal(out,oracle),(job,key,'recency oracle')
        scores[key]['recency']=evaluate(np.stack([out[e-1].reshape(-1) for _,e in records]))
        occ=[]
        for _,e in records:
            occ.append(np.stack([np.any(s[max(0,e-hi):max(0,e-lo)],axis=0) if e>lo else np.zeros(s.shape[1],bool) for lo,hi in ((0,12),(12,36),(36,72))]).reshape(-1))
        scores[key]['occupancy']=evaluate(np.stack(occ))
    outpath=path.with_name(path.stem+'_shadow.npz');arrays=dict(fixed=a,sem=b,**banks)
    if verify:
        with np.load(outpath,allow_pickle=False) as z:
            for k,v in arrays.items():assert np.array_equal(z[k],v),(job,k)
            assert z['graph_digest'].item()==digest
    else:np.savez_compressed(outpath,graph_digest=digest,**arrays)
    result=dict(seed=seed,gap=gap,mode=mode,physical_ticks=len(ticks),awake_windows=int(awake.sum()),awake_test=int(awake[teidx].sum()),phase_events=json.loads(data['transitions'].item()),graph=sem.graph(),graph_digest=digest,base_identical=True,test_sem_events=int(sum(b[i:e,52:].sum() for i,e in records[teidx])),scores=scores)
    print(seed,gap,mode,'scores',{k:{n:round(v['accuracy'],3) for n,v in q.items()} for k,q in scores.items()},flush=True);return result

if __name__=='__main__':
    import argparse
    from functools import partial
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['capture','analyze','verify'],required=True);p.add_argument('--workers',type=int,default=3);args=p.parse_args();jobs=[(s,g,m) for s in SEEDS for g,m in CONDITIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:r=list(pool.map(capture if args.stage=='capture' else partial(analyze,verify=args.stage=='verify'),jobs))
    if args.stage!='capture':(ROOT/'results'/f'{args.stage}_22.json').write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False))
