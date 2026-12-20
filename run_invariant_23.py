"""IID cue classes, mixed training gaps and unseen held-out gaps. Real host frames."""
from run_state_coupled_21 import make,ROUTE,ROOT,ProcessPoolExecutor,np,torch,F,json
SEEDS=(4603,4703,4801)
GROW,FIT,TEST=24,36,36

def schedule(seed):
    g=torch.Generator().manual_seed(seed+600);base=torch.zeros(3,64)
    for k in range(3):base[k,k*20:(k+1)*20]=torch.rand(20,generator=g)+.5
    base=F.normalize(base,dim=1);rng=np.random.default_rng(seed+777);rows=[]
    for i in range(GROW+FIT+TEST):
        k=int(rng.integers(3));gap=int(rng.choice([0,24] if i<GROW+FIT else [12,36,48]));noise=bool(rng.integers(2))
        cue=F.normalize((base[k]+.025*torch.randn(64,generator=g)).clamp_min(0),dim=0)
        distractor=F.normalize(torch.rand(64,generator=g),dim=0)
        rows.append((k,gap,noise,cue,distractor))
    return rows

def capture(seed):
    torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.training_active=False
    common=F.normalize(torch.cat((torch.zeros(60),torch.full((4,),.5))),dim=0)
    sp=[];ch=[];native=[];ticks=[];y=[];records=[];conditions=[];awake=[]
    for k,gap,noise,cue,distractor in schedule(seed):
        begin=len(ticks);phases=[]
        for x in [cue]+([distractor if noise else torch.zeros(64)]*(gap//12))+[common]:
            o=c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE);phases.append(c.chemistry.phase)
            for f in o.zone_event_frames:
                sp.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ch.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(int(f.tick_id));native.append(f.mesh_activity.mean(0).cpu().numpy().copy())
        y.append((k+1)%3);records.append((begin,len(ticks)));conditions.append((gap,int(noise)));awake.append(all(p=='awake' for p in phases))
    assert np.all(np.diff(ticks)==1)
    np.savez_compressed(ROOT/'results'/f'invariant23_{seed}.npz',spikes=np.stack(sp),zone_state=np.stack(ch),ticks=np.array(ticks),host=np.stack(native),labels=np.array(y),records=np.array(records),conditions=np.array(conditions),awake=np.array(awake),transitions=json.dumps(list(c.chemistry.phase_events)))
    print(seed,len(ticks),sum(awake),c.chemistry.phase_events,flush=True)
    return len(ticks)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:print(list(pool.map(capture,SEEDS)))
