"""Actual host tagged replay after supervised synthetic cue recognition."""
from pathlib import Path
import sys,json,time,hashlib,copy,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced,differences
from run_integration_06 import MODES
IDS=[0,1,2]
def weights(c):return [(s.w_slow.clone(),s.w_fast.clone(),s.tag.clone()) for s in [col.w_ff for col in c.moe_cortex.columns]]
def digest(rows):
    h=hashlib.sha256()
    for row in rows:
        for t in row:h.update(t.numpy().tobytes())
    return h.hexdigest()
def sums(rows):return dict(slow_l1=sum(float(a.abs().sum()) for a,b,t in rows),fast_l1=sum(float(b.abs().sum()) for a,b,t in rows),tags=sum(int(t.count_nonzero()) for a,b,t in rows))
def state(c):
    ch=c.chemistry;r=ch.zone_atp/(1+(ch.zone_ado/.35)**2);return dict(tick=int(ch.tick),phase=ch.phase,atp=float(ch.zone_atp.mean()),ado=float(ch.zone_ado.mean()),release=float(r.mean()),min_release=float(r.min()))
def dataset(seed):
    g=torch.Generator().manual_seed(seed+600);base=torch.zeros(3,64)
    for j in IDS:base[j,j*20:(j+1)*20]=torch.rand(20,generator=g)+.5
    base=F.normalize(base,dim=1)
    def make(n):
        return [(k,F.normalize((base[k]+.025*torch.randn(64,generator=g)).clamp_min(0),dim=0)) for _ in range(n) for k in torch.randperm(3,generator=g).tolist()]
    return make(24),make(12)
def evaluate(c,rows,ablate=False):
    snap=c.export_runtime_state();c.learning_enabled=False;c.life.training_active=False
    if ablate:
        for col in c.moe_cortex.columns:col.w_ff.w_fast.zero_()
    pred=[];nll=[];awake=0
    for k,cue in rows:
        out=c.life.present(c,cue,plastic_override=False);logits=c.spiking_language_loop.predict(out,IDS);pred.append(int(logits.argmax()));nll.append(float(-logits.log_softmax(0)[k]));awake+=int(c.chemistry.phase=='awake')
    c.load_runtime_state(snap,remove_missing_attributes=True)
    assert differences(snap,c.export_runtime_state())==[]
    correct=sum(p==k for p,(k,_) in zip(pred,rows))
    return dict(correct=correct,n=len(rows),accuracy=correct/len(rows),nll=float(np.mean(nll)),awake_windows=awake,predictions=pred)
def run(job):
    seed,mode=job;torch.set_num_threads(1);start=time.perf_counter();c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.scco_metabolic_mode='calcium';c.life.cfg.criticality_control_enabled=False
    train,test=dataset(seed);initial=weights(c);losses=[];apical=[];train_correct=0
    for k,cue in train:
        assert c.chemistry.phase=='awake'
        out=c.life.present(c,cue,plastic_override=True);scores=c.spiking_language_loop.predict(out,IDS);train_correct+=int(int(scores.argmax())==k)
        stat=c.spiking_language_loop.learn(out,k,IDS);losses.append(stat['loss']);apical.append(stat['apical_error_norm']);c.life.record_credit(c,cue,out,stat['loss'])
    learned=weights(c);before=state(c);pretest=evaluate(c,test);preablate=evaluate(c,test,True)
    assert digest(learned)==digest(weights(c));assert len(c.life.replay)==len(train)
    print(seed,mode,'trained',before,sums(learned),'loss',np.mean(losses),'test',pretest['accuracy'],flush=True)
    c.life.sleep_report={};c.life.training_active=False
    if mode=='replay_zero':c.life.cfg.replay_transfer=0.
    if mode=='rest_only':c.life.replay.clear()
    c.chemistry.request_sleep();last=0;events=[];loads=[]
    for i in range(5000):
        c.life.tick(c,torch.zeros(64));ch=c.chemistry
        loads.append(float((ch.zone_load+ch.physiology_cfg.calcium_load_gain*ch.last_inputs['calcium_load_signal']).mean()))
        if c.life.replay_events!=last:
            assert c.life.replay_events==last+1
            events.append(dict(**state(c),queue=len(c.life.replay),stats=copy.deepcopy(c.life.sleep_report['cortical_tagged_replay'])));last=c.life.replay_events
        if (i+1)%1000==0 or ch.phase=='awake':print(seed,mode,'rest',i+1,state(c),'replays',last,flush=True)
        if ch.phase=='awake':break
    after=state(c);post=weights(c);result=dict(seed=seed,mode=mode,before=before,after=after,train_n=len(train),train_accuracy=train_correct/len(train),loss_mean=float(np.mean(losses)),loss_first=float(np.mean(losses[:12])),loss_last=float(np.mean(losses[-12:])),apical_mean=float(np.mean(apical)),initial=sums(initial),learned=sums(learned),post=sums(post),learned_hash=digest(learned),post_hash=digest(post),queue_remaining=len(c.life.replay),rest_ticks=i+1,mean_load=float(np.mean(loads)),replay=copy.deepcopy(c.life.sleep_report.get('cortical_tagged_replay',{})),events=events,pretest=pretest,preablate=preablate,posttest=None,postablate=None,slow_shift_l1=sum(float((a-d).abs().sum()) for (a,b,t),(d,e,u) in zip(post,learned)),fast_shift_l1=sum(float((b-e).abs().sum()) for (a,b,t),(d,e,u) in zip(post,learned)),effective_shift_l1=sum(float(((a+b)-(d+e)).abs().sum()) for (a,b,t),(d,e,u) in zip(post,learned)))
    if ch.phase=='awake':result.update(posttest=evaluate(c,test),postablate=evaluate(c,test,True))
    result['seconds']=time.perf_counter()-start
    (ROOT/'results'/f'consolidation14_{seed}_{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(seed,mode,'DONE',result['replay'],result['posttest'] and result['posttest']['accuracy'],flush=True);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2237,2341]);p.add_argument('--workers',type=int,default=3);p.add_argument('--modes',nargs='+',default=['capture','replay_zero','rest_only']);a=p.parse_args()
    jobs=[(s,m) for s in a.seeds for m in a.modes]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(run,jobs))
    (ROOT/'results/consolidation_14.json').write_text(json.dumps(dict(runs=r,note='Synthetic supervised current-cue recognition. Fast ablation is diagnostic, not physiological forgetting. No language task. Criticality homeostasis disabled to isolate FF transfer.'),indent=2,allow_nan=False))
