"""Short natural admission assay of new diagnostic path; no manual tags."""
from run_consolidation_14 import *

def main():
    seed=2473;c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c);c.life.cfg.ticks_per_token=12;c.scco_metabolic_mode='calcium';c.life.cfg.criticality_control_enabled=False;c.life.cfg.replay_audit_enabled=True
    train,_=dataset(seed);losses=[]
    for k,cue in train[:18]:
        out=c.life.present(c,cue,plastic_override=True);st=c.spiking_language_loop.learn(out,k,IDS);c.life.record_credit(c,cue,out,st['loss']);losses.append(st['loss'])
    c.life.sleep_report={};before=weights(c);c.chemistry.request_sleep();last=0;events=[]
    for i in range(500):
        c.life.tick(c,torch.zeros(64))
        if c.life.replay_events>last:
            last=c.life.replay_events;events.append(dict(state=state(c),stats=copy.deepcopy(c.life.sleep_report)))
        if last>=5:break
    after=weights(c)
    out=dict(seed=seed,training_windows=18,loss_mean=float(np.mean(losses)),sleep_ticks=i+1,before=sums(before),after=sums(after),events=events,report=c.life.sleep_report,effective_shift_l1=sum(float(((a+b)-(d+e)).abs().sum()) for (a,b,t),(d,e,u) in zip(after,before)))
    (ROOT/'results/audit_14.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(out['report'],flush=True)
if __name__=='__main__':main()
