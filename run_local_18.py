"""Paired native training: I-16 interval snapshots vs I-18 local net receipts."""
from run_consolidation_14 import *
from ziwago.scco.local_credit import LocalCredit
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot
from ziwago.core.local_credit_hooks import ACTIVE

LIMITS=dict(capacity=24,max_claims=4096,per_episode=256,ttl=4096)

def train(seed,local):
    c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.life.cfg.criticality_control_enabled=False
    syn=[col.w_ff for col in c.moe_cortex.columns];epochs=[0]*len(syn)
    ref=EpisodeLedger(**LIMITS);observer=LocalCredit(syn,epochs,**LIMITS) if local else None
    train,test=dataset(seed);stats=[];loss=[];started=time.perf_counter()
    for e,(k,cue) in enumerate(train[:48]):
        start=int(c.chemistry.tick)
        # Dense reference only in this comparison, never inside LocalCredit.
        before=fast_snapshot(syn)
        token=observer.begin(e,start,epochs) if observer else None
        try:
            out=c.life.present(c,cue,plastic_override=True);assert c.chemistry.phase=='awake'
            stat=c.spiking_language_loop.learn(out,k,IDS);loss.append(stat['loss']);c.life.record_credit(c,cue,out,stat['loss'])
            tick=int(c.chemistry.tick)
            if observer:
                observed=observer.commit(token,tick,stat['loss'],epochs)
                stats.append(observed)
            expected=ref.record(e,tick,stat['loss'],before,syn)
            if observer:
                assert observer.ledger.claims==ref.claims and observer.ledger.expected==ref.expected
                assert observer.ledger.report()==ref.report()
                for name in ('observed_growth_l1','recorded_growth_l1'):
                    assert abs(observed[name]-expected[name])<1e-10,(name,observed[name],expected[name])
                assert observed['recorded_contacts']==expected['recorded_contacts']
        except BaseException:
            if observer and observer.pending:observer.abort(token,int(c.chemistry.tick),epochs)
            raise
    elapsed=time.perf_counter()-started
    assert ACTIVE.get() is None
    snap=c.export_runtime_state();result=dict(physical_ticks=int(c.chemistry.tick),episodes=48,
        host_hash=digest(weights(c)),loss_mean=float(np.mean(loss)),ledger=ref.report(),seconds=elapsed,
        dense_reference_weight_values=2*48*sum(s.w_fast.numel() for s in syn))
    if observer:
        result.update({k:sum(r[k] for r in stats) for k in ('mutation_calls','dense_mask_cells','index_visits','initial_values_sampled','skipped_decay_scans','topology_events','replaced_addresses')})
        result['local_weight_values']=2*result['initial_values_sampled']
        result['max_scratch_contacts']=max(r['initial_values_sampled'] for r in stats)
        result['receipt_matches']=len(stats)
        cc=[torch.zeros(s.n_pre) for s in syn]
        for item in c.life.replay[-1]['columns']:cc[item['id']]=item['pre'].clone()
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'credit.json';observer.save(p,tick,epochs);a,b=copy.deepcopy(syn),copy.deepcopy(syn)
            from ziwago.scco.transactional_credit import TransactionalCredit
            x=LocalCredit.load(p,a,tick,epochs);y=TransactionalCredit.load(p,b,tick,epochs)
            result['capture']=x.capture(0,47,tick,epochs,cc,.1)
            assert result['capture']==y.capture(0,47,tick,epochs,cc,.1) and x._payload()==y._payload()
            result['restored_capture_exact']=True
    result['diagnostic']=evaluate(c,test)
    assert differences(snap,c.export_runtime_state())==[]
    return result,snap,ref

def run(seed):
    print(seed,'baseline',flush=True);base,s0,r0=train(seed,False)
    print(seed,'local',flush=True);local,s1,r1=train(seed,True)
    assert differences(s0,s1)==[],differences(s0,s1)
    assert r0.claims==r1.claims and r0.expected==r1.expected
    assert base['diagnostic']==local['diagnostic']
    result=dict(seed=seed,baseline=base,local=local,host_exact=True,predictions_exact=True)
    print(seed,json.dumps(result),flush=True);return result
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:r=list(pool.map(run,[3203,3307]))
    (ROOT/'results'/'local_18.json').write_text(json.dumps(dict(runs=r,note='Real training, synthetic classes. Dense reference intentionally also computed in local run for equivalence. Timings include this verification, not production throughput. Capture on isolated copies only.'),indent=2,allow_nan=False))
