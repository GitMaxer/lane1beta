"""Actual host learning; transaction fault tests on exclusive copies."""
from run_consolidation_14 import *
from ziwago.scco.transactional_credit import TransactionalCredit
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot
from unittest.mock import patch
import tempfile

def run17(seed):
    c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.life.cfg.criticality_control_enabled=False
    syn=[col.w_ff for col in c.moe_cortex.columns];epochs=[0]*len(syn)
    limits=dict(capacity=24,max_claims=4096,per_episode=256,ttl=4096)
    tx=TransactionalCredit(syn,epochs,**limits);ref=EpisodeLedger(**limits)
    train,test=dataset(seed)
    for e,(k,cue) in enumerate(train[:48]):
        start=int(c.chemistry.tick);before=fast_snapshot(syn);token=tx.begin(e,start,epochs)
        out=c.life.present(c,cue,plastic_override=True);assert c.chemistry.phase=='awake'
        stat=c.spiking_language_loop.learn(out,k,IDS);n=len(c.life.replay);c.life.record_credit(c,cue,out,stat['loss']);assert len(c.life.replay)==n+1
        tick=int(c.chemistry.tick);actual=tx.commit(token,tick,stat['loss'],epochs)
        assert actual==ref.record(e,tick,stat['loss'],before,syn) and tx.ledger.claims==ref.claims and tx.ledger.expected==ref.expected
    cc=[torch.zeros(s.n_pre) for s in syn]
    for item in c.life.replay[-1]['columns']:cc[item['id']]=item['pre'].clone()
    original=weights(c);a,b=copy.deepcopy(syn),copy.deepcopy(syn)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'credit.json';tx.save(p,tick,epochs);size=p.stat().st_size
        x=TransactionalCredit.load(p,a,tick,epochs);y=TransactionalCredit.load(p,b,tick,epochs)
        assert x._payload()==y._payload()==tx._payload()
        ep=47;initial=x._payload();real=EpisodeLedger.capture;injected=[]
        def fail(l,*args,**kwargs):
            v=real(l,*args,**kwargs);injected.append(v['transfers']);raise RuntimeError('injected')
        with patch.object(EpisodeLedger,'capture',fail):
            try:x.capture(0,ep,tick,epochs,cc,.1)
            except RuntimeError as err:assert str(err)=='injected'
            else:raise AssertionError('fault not propagated')
        assert injected[0]>0 and x._payload()==initial
        first=x.capture(0,ep,tick,epochs,cc,.1);assert first==y.capture(0,ep,tick,epochs,cc,.1) and x._payload()==y._payload()
        x.save(p,tick,epochs);x=TransactionalCredit.load(p,a,tick,epochs)
        try:x.capture(0,ep,tick,epochs,cc,.1)
        except ValueError:pass
        else:raise AssertionError('duplicate accepted')
        follow=x.capture(1,ep,tick,epochs,cc,.1);assert follow==y.capture(1,ep,tick,epochs,cc,.1) and x._payload()==y._payload()
        z=next(iter(x.ledger.claims))[0];before_count=x.ledger.count;unaffected={k:v.copy() for k,v in x.ledger.claims.items() if k[0]!=z};new=epochs.copy();new[z]=1
        x.notify_generations(tick,new);assert x.ledger.claims==unaffected
        try:x.capture(2,ep,tick,epochs,cc,.1)
        except ValueError:pass
        else:raise AssertionError('stale epoch accepted')
    assert digest(original)==digest(weights(c));evaluation=evaluate(c,test);assert digest(original)==digest(weights(c))
    result=dict(seed=seed,committed=48,tick=tick,checkpoint_bytes=size,claims=tx.ledger.count,receipts=len(tx.ledger.receipts),fault_transfers_rolled_back=injected[0],rollback_exact=True,first=first,followup=follow,restored_capture_exact=True,duplicate_rejected=True,epoch_invalidated_claims=before_count-x.ledger.count,unaffected_claims_preserved=True,stale_epoch_rejected=True,host_unchanged=True,diagnostic=evaluation)
    print(seed,json.dumps(result),flush=True);return result
if __name__=='__main__':
    torch.set_num_threads(1)
    results=[run17(s) for s in (3001,3109)]
    (ROOT/'results'/'transactional_17.json').write_text(json.dumps(dict(runs=results,note='Host training real; capture and fault injection only on exclusive copies. Explicit externally reported zone generations, not automatic topology tracking. No functional retention experiment.'),indent=2,allow_nan=False))
