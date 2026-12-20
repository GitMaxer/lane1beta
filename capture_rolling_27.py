"""Rolling own-reference calibration with interleaved held-out blocks; no resets."""
from capture_alignment_26 import make, ROUTE, ROOT, ProcessPoolExecutor, np, torch, json, schedule
from ziwago.scco.state_retention import RecencyBank
from analyze_sleep_10 import phases
SEEDS=(7207,7307)
FIT=32; ANCHORS=12; HELD=24

def run(seed):
    torch.set_num_threads(1)
    c=make(seed); c.learning_enabled=False; c.life.learning_enabled=False; c.life.training_active=False; c.scco_metabolic_mode='calcium'
    rows=schedule(seed); sp=[]; ch=[]; ticks=[]; records=[]; ids=[]; stages=[]; labels=[]
    def add(o):
        for f in o.zone_event_frames:
            sp.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ch.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(int(f.tick_id))
    def present(k,stage):
        y,gap,noise,gap2,xs=rows[k]; b=len(ticks)
        for x in xs:add(c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE))
        records.append((b,len(ticks)));ids.append(k);stages.append(stage);labels.append(y)
    for k in range(FIT):present(k,'reference')
    # Same actual sensory cues, reference responses recorded on this very trajectory.
    for k in range(ANCHORS):present(k,'late')
    sleep_start=len(ticks); c.chemistry.request_sleep()
    for _ in range(6000):
        add(c.life.tick(c,torch.zeros(64)))
        if c.chemistry.phase=='awake':break
    sleep_end=len(ticks); woke=c.chemistry.phase=='awake'
    for block in range(2):
        for k in range(ANCHORS):present(k,f'recovered{block}')
        for k in range(40+12*block,40+12*(block+1)):present(k,f'held{block}')
    t=np.array(ticks);s=np.stack(sp);chem=np.stack(ch);rec=np.array(records);assert np.all(np.diff(t)==1)
    p=phases(t,list(c.chemistry.phase_events)); st=np.array(stages); awake=np.array([np.all(p[b:e]=='awake') for b,e in rec])
    np.savez_compressed(ROOT/'results'/f'rolling27_{seed}.npz',spikes=s,zone_state=chem,ticks=t,records=rec,ids=np.array(ids),stages=st,labels=np.array(labels),awake=awake,transitions=json.dumps(list(c.chemistry.phase_events)),sleep_start=sleep_start,sleep_end=sleep_end)
    out=dict(seed=seed,ticks=len(t),sleep_ticks=sleep_end-sleep_start,woke=woke,awake={k:int(awake[st==k].sum()) for k in np.unique(st)},counts={k:int((st==k).sum()) for k in np.unique(st)},phases={k:{v:int(sum((p[b:e]==v).sum() for b,e in rec[st==k])) for v in ('awake','nrem','rem')} for k in np.unique(st)})
    print(out,flush=True);return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:r=list(pool.map(run,SEEDS))
    (ROOT/'results'/'rolling_capture_27.json').write_text(json.dumps(dict(runs=r),indent=2))
