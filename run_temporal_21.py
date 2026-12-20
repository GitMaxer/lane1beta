"""Synthetic future-event prediction on real host frames; matched 52 base ports.
A noisy class cue, then identical C. Target is defined by a fixed permutation of
first class, never presented to host. No operational language head is fitted.
"""
from run_state_coupled_21 import *
from replay_integration_06 import CFG,wiring,act
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.shadow_bridge import ShadowMesh
from ziwago.scco.language_probe import TemporalProbe

def run_temporal(seed):
    c=make(seed); c.learning_enabled=False;c.life.training_active=False
    tr,te=dataset(seed);rows=tr[:48]+te;common=torch.zeros(64);common[60:]=.5;common=F.normalize(common,dim=0)
    sp=[];ch=[];native=[];ticks=[];y=[];awake=0
    for k,cue in rows:
        for x in (cue,common):
            o=c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE)
            for f in o.zone_event_frames:
                sp.append(f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8));ch.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(int(f.tick_id));native.append(f.mesh_activity.mean(0).cpu().numpy().copy())
        y.append((k+1)%3);awake+=int(c.chemistry.phase=='awake')
    sp=np.stack(sp);ch=np.stack(ch);native=np.stack(native);ticks=np.array(ticks);y=np.array(y);assert np.all(np.diff(ticks)==1)
    # First 24 episodes for unlabeled growth, next 24 for fitting probes, 36 final test.
    edges=[e for e in wiring(3.) if e.target<52];start=int(ticks[0]);fixed=ShadowMesh(CFG,edges,stream_ids=('org',),start_tick=start)
    sem=AdaptiveMesh(CFG,edges,adaptive=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25),stream_ids=('org',),start_tick=start)
    a=[];b=[];freeze=24*24;digest=None
    for j,(t,s,z) in enumerate(zip(ticks,sp,ch)):
        if j==freeze:digest=sem.graph_digest()
        q=act(t,z);a.append(fixed.step(s[:,None,:],q,stream_ids=('org',)).activity[0].copy());b.append(sem.step(s[:,None,:],q,stream_ids=('org',),learn=j<freeze).activity[0].copy())
    a=np.stack(a);b=np.stack(b);assert np.array_equal(a,b*np.r_[np.ones(52,dtype=np.uint8),np.zeros(12,dtype=np.uint8)]) and sem.graph_digest()==digest
    streams={'zone':sp.reshape(len(sp),-1),'native_mesh':native,'fixed52':a,'sem':b};scores={};tridx=np.arange(24,48);teidx=np.arange(48,84)
    def evaluate(x):
        x=torch.tensor(x,dtype=torch.float32);f={'y':torch.tensor(y[tridx]),'x':x[tridx]};t={'y':torch.tensor(y[teidx]),'x':x[teidx]};return probe(f,t,'x')
    for key,s in streams.items():
        windows=s.reshape(len(rows),24,-1);scores[key]={}
        for horizon,window in [('last_cue',windows[:,12:]),('full_prefix',windows)]:
            scores[key][horizon]=evaluate(window.reshape(len(rows),-1))
        if key=='sem':
            # Refit with zero SEM as exact matched-base control; fixed52 already identical.
            scores[key]['test_events']=int(windows[teidx,:,52:].sum());scores[key]['last_test_events']=int(windows[teidx,12:,52:].sum())
    result=dict(seed=seed,n_growth=24,n_fit=24,n_test=36,physical_ticks=len(ticks),awake_windows=awake,graph=sem.graph(),graph_digest=digest,base_identical=True,scores=scores)
    np.savez_compressed(ROOT/'results'/f'temporal21_{seed}.npz',spikes=sp,zone_state=ch,ticks=ticks,host=native,fixed=a,sem=b,labels=y)
    print(seed,'temporal',scores,flush=True);return result
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:r=list(pool.map(run_temporal,[4201,4303]))
    (ROOT/'results'/'temporal_21.json').write_text(json.dumps(dict(runs=r,note='Synthetic future label permutation of first cue; identical second cue. Target never shown to host. Diagnostic probes, not native generation. Fixed and SEM same base ports; SEM frozen before probe fit.'),indent=2,allow_nan=False))
