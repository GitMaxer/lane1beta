"""IID orders, same cue vectors within each episode, unknown gaps; paired recovery."""
from run_state_coupled_21 import make,ROUTE,ROOT,ProcessPoolExecutor,np,torch,F,json,differences
SEEDS=(5407,5501,5603)
GROW,FIT,TEST=20,28,24

def schedule(seed):
    g=torch.Generator().manual_seed(seed+600);rng=np.random.default_rng(seed+777)
    bases=torch.zeros(3,64)
    for i in range(3):bases[i,i*20:(i+1)*20]=torch.rand(20,generator=g)+.5
    bases=F.normalize(bases,dim=1);rows=[]
    for i in range(GROW+FIT+TEST):
        y=int(rng.integers(2));gap=int(rng.choice([0,12] if i<GROW+FIT else [24,36]));noise=bool(rng.integers(2));gap2=int(rng.choice([0,12]));
        a,b,c=[F.normalize((v+.015*torch.randn(64,generator=g)).clamp_min(0),dim=0) for v in bases];d=F.normalize(torch.rand(64,generator=g),dim=0) if noise else torch.zeros(64)
        xs=([a,b] if y==0 else [b,a]);rows.append((y,gap,noise,gap2,[xs[0]]+[d]*(gap//12)+[xs[1]]+[d]*(gap2//12)+[c]))
    return rows

def capture(seed):
    torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.learning_enabled=False;c.life.training_active=False;c.scco_metabolic_mode='calcium';rows=schedule(seed)
    sp=[];ch=[];ticks=[];records=[];labels=[];conditions=[];awake=[]
    def add(o):
        for f in o.zone_event_frames:
            sp.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ch.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(int(f.tick_id))
    def present(rs):
        for y,gap,noise,gap2,xs in rs:
            b=len(ticks);ph=[]
            for x in xs:
                add(c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE));ph.append(c.chemistry.phase)
            records.append((b,len(ticks)));labels.append(y);conditions.append((gap,int(noise),gap2));awake.append(all(p=='awake' for p in ph))
    present(rows[:GROW+FIT]);origin=c.export_runtime_state();prefix=[v.copy() for v in (sp,ch,ticks,records,labels,conditions,awake)];n=len(ticks);out={}
    for mode in ('immediate','sleep'):
        c.load_runtime_state(origin,remove_missing_attributes=True);assert differences(origin,c.export_runtime_state())==[]
        sp,ch,ticks,records,labels,conditions,awake=[v.copy() for v in prefix]
        if mode=='sleep':
            c.chemistry.request_sleep()
            for _ in range(6000):
                add(c.life.tick(c,torch.zeros(64)))
                if c.chemistry.phase=='awake':break
        rest_end=len(ticks);woke=c.chemistry.phase=='awake';present(rows[GROW+FIT:]);assert np.all(np.diff(ticks)==1)
        np.savez_compressed(ROOT/'results'/f'order25_{seed}_{mode}.npz',spikes=np.stack(sp),zone_state=np.stack(ch),ticks=np.array(ticks),records=np.array(records),labels=np.array(labels),conditions=np.array(conditions),awake=np.array(awake),rest_end=rest_end,transitions=json.dumps(list(c.chemistry.phase_events)))
        out[mode]=dict(ticks=len(ticks),prefix=n,rest=rest_end-n,woke=woke,awake=sum(awake),test_awake=sum(awake[GROW+FIT:]));print(seed,mode,out[mode],flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as p:r=list(p.map(capture,SEEDS))
    (ROOT/'results'/'capture_25.json').write_text(json.dumps(dict(runs=r,seeds=SEEDS),indent=2))
