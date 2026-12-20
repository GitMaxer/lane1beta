"""Actual host observations, offline exclusive FF capture, no live replay change."""
from run_consolidation_14 import *
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot
from ziwago.scco.replay_qualification import qualified_capture

def run16(seed):
    c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.life.cfg.criticality_control_enabled=False
    syn=[col.w_ff for col in c.moe_cortex.columns]
    ledger=EpisodeLedger(capacity=24,max_claims=4096,per_episode=256,ttl=4096)
    train,test=dataset(seed);rows=[];cues={}
    for e,(k,cue) in enumerate(train[:48]):
        before=fast_snapshot(syn);out=c.life.present(c,cue,plastic_override=True)
        assert c.chemistry.phase=='awake'
        stat=c.spiking_language_loop.learn(out,k,IDS);n=len(c.life.replay);c.life.record_credit(c,cue,out,stat['loss']);assert len(c.life.replay)==n+1
        end=fast_snapshot(syn);r=ledger.record(e,int(c.chemistry.tick),stat['loss'],before,syn)
        assert all(torch.equal(a,b) for a,b in zip(end,fast_snapshot(syn)))
        cc=[torch.zeros(s.n_pre) for s in syn]
        for item in c.life.replay[-1]['columns']:cc[item['id']]=item['pre'].clone()
        cues[e]=cc;rows.append(dict(episode=e,loss=stat['loss'],**r,**ledger.report()))
    final=weights(c);eval_result=evaluate(c,test);assert digest(final)==digest(weights(c))
    ep=47;cs=cues[ep];legacy=copy.deepcopy(syn);qualified=copy.deepcopy(syn);ll=copy.deepcopy(ledger)
    old_shares={k:dict(v) for k,v in ll.claims.items()};other_before=ll.mass()-ll.mass(ep)
    old_slow=[s.w_slow.clone() for s in syn]
    legacy_stats=[qualified_capture(s,cu,.1) for s,cu in zip(legacy,cs)]
    a=ll.capture(ep,qualified,cs,.1)
    def measure(branch):
        l1=unowned_or_other=outside=0.;n=0;err=0.
        for z,(s,b) in enumerate(zip(branch,syn)):
            d=(s.w_slow.double()-old_slow[z].double());l1+=float(d.abs().sum());n+=int(d.count_nonzero())
            err=max(err,float(((s.w_slow.double()+s.w_fast.double())-(b.w_slow.double()+b.w_fast.double())).abs().max()))
            for r,p in d.ne(0).nonzero().tolist():
                own=abs(old_shares.get((z,r,p),{}).get(ep,0.));v=abs(float(d[r,p]));unowned_or_other+=max(0.,v-own);outside+=v if own==0 else 0.
        return dict(transfer_l1=l1,transfers=n,transfer_beyond_episode_claim_l1=unowned_or_other,transfer_without_episode_claim_l1=outside,max_sum_error=err)
    result=dict(seed=seed,train=len(rows),test=eval_result,ledger=ledger.report(),episode=ep,episode_mass=ledger.mass(ep),other_mass_before=other_before,other_mass_after=ll.mass()-ll.mass(ep),legacy=measure(legacy),responsibility=measure(qualified),capture=a,observations=rows,fast_l1=sum(float(s.w_fast.abs().sum()) for s in syn),host_unchanged=digest(final)==digest(weights(c)))
    print(seed,{k:v for k,v in result.items() if k not in ('observations','test')},flush=True)
    return result
if __name__=='__main__':
    torch.set_num_threads(1)
    r=[run16(s) for s in (2801,2903)]
    (ROOT/'results'/'responsibility_16.json').write_text(json.dumps(dict(runs=r,note='Observed net FF changes over each actual training presentation. Offline isolated copies only. Unowned includes truncated and evicted claims; not proven other episode. No live sleep or functional retention claim.'),indent=2,allow_nan=False))
