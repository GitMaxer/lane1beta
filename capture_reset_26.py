"""Short matched trials: reset whole runtime between trials, not within a cue.
Reuses I-26 seeds/schedule and prefix, does not count as new independent seeds.
"""
from capture_alignment_26 import make,ROUTE,ROOT,ProcessPoolExecutor,np,torch,json,differences,schedule,FIT
from ziwago.scco.state_retention import RecencyBank
from analyze_sleep_10 import phases
SEEDS=(6007,6101)
ANCHORS=16
HELD=24

def run(seed):
    torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.learning_enabled=False;c.life.training_active=False;c.scco_metabolic_mode='calcium';rows=schedule(seed)[:FIT+ANCHORS+HELD]
    executed=0;restored=0
    def present(row):
        nonlocal executed
        y,gap,noise,gap2,xs=row;events=[];ticks=[]
        for x in xs:
            o=c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE)
            for f in o.zone_event_frames:events.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ticks.append(int(f.tick_id))
        executed+=len(ticks);p=phases(np.array(ticks),list(c.chemistry.phase_events));b=RecencyBank(192,start_tick=ticks[0],bands=(12,36,96))
        for t,x in zip(ticks,events):v=b.step(t,x.ravel())
        return v,np.all(p=='awake'),len(ticks)
    pre=[present(row) for row in rows[:FIT]];origin=c.export_runtime_state();features={};awake={};lengths={};rest=0
    for mode in ('immediate','sleep'):
        c.load_runtime_state(origin,remove_missing_attributes=True);assert differences(origin,c.export_runtime_state())==[]
        if mode=='sleep':
            c.chemistry.request_sleep()
            for _ in range(6000):
                c.life.tick(c,torch.zeros(64));rest+=1;executed+=1
                if c.chemistry.phase=='awake':break
        assert c.chemistry.phase=='awake';endpoint=c.export_runtime_state();outs=[]
        for row in rows[FIT:]:
            c.load_runtime_state(endpoint,remove_missing_attributes=True);assert differences(endpoint,c.export_runtime_state())==[];restored+=1
            outs.append(present(row))
        c.load_runtime_state(endpoint,remove_missing_attributes=True);assert differences(endpoint,c.export_runtime_state())==[]
        results=pre+outs;features[mode]=np.stack([v for v,a,n in results]);awake[mode]=np.array([a for v,a,n in results]);lengths[mode]=np.array([n for v,a,n in results]);print(seed,mode,'awake',sum(awake[mode]),'of',len(results),'ticks',executed,flush=True)
    np.savez_compressed(ROOT/'results'/f'reset26_{seed}.npz',labels=np.array([r[0] for r in rows]),**{k+'_'+m:v[m] for k,v in [('features',features),('awake',awake),('lengths',lengths)] for m in features})
    return dict(seed=seed,executed=executed,rest=rest,exact_trial_starts=restored,awake={m:int(a.sum()) for m,a in awake.items()})
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as p:r=list(p.map(run,SEEDS))
    (ROOT/'results'/'reset_capture_26.json').write_text(json.dumps(dict(runs=r),indent=2))
