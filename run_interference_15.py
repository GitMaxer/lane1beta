"""Paired real-host capture qualification and conflicting supervised experience.
No external assets. The three-class task is synthetic, not language.
"""
from run_consolidation_14 import *


def learn_rows(c, rows, record=True):
    loss=[]
    for k,cue in rows:
        if c.chemistry.phase != 'awake':break
        out=c.life.present(c,cue,plastic_override=True)
        if c.chemistry.phase != 'awake':break
        stat=c.spiking_language_loop.learn(out,k,IDS)
        loss.append(stat['loss'])
        if record:c.life.record_credit(c,cue,out,stat['loss'])
    return loss


def shifts(a,b):
    return dict(slow_l1=sum(float((x-u).abs().sum()) for (x,y,t),(u,v,z) in zip(a,b)),
                fast_l1=sum(float((y-v).abs().sum()) for (x,y,t),(u,v,z) in zip(a,b)),
                effective_l1=sum(float(((x+y)-(u+v)).abs().sum()) for (x,y,t),(u,v,z) in zip(a,b)))


def run15(job):
    seed,mode=job;torch.set_num_threads(1);start=time.perf_counter();c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.scco_metabolic_mode='calcium';c.life.cfg.criticality_control_enabled=False
    c.life.cfg.replay_audit_enabled=True;c.life.cfg.replay_qualification_enabled=(mode=='qualified')
    train,test=dataset(seed);initial=weights(c);losses=learn_rows(c,train);assert len(losses)==len(train)
    learned=weights(c);before=state(c);pretest=evaluate(c,test);assert digest(learned)==digest(weights(c));assert len(c.life.replay)==len(train)
    c.life.sleep_report={};c.life.training_active=False
    if mode=='rest_only':c.life.replay.clear()
    c.chemistry.request_sleep();last=0;events=[];loads=[];t0=time.perf_counter()
    for i in range(5000):
        c.life.tick(c,torch.zeros(64));ch=c.chemistry
        loads.append(float((ch.zone_load+ch.physiology_cfg.calcium_load_gain*ch.last_inputs['calcium_load_signal']).mean()))
        if c.life.replay_events!=last:
            assert c.life.replay_events==last+1
            events.append(dict(**state(c),queue=len(c.life.replay),stats=copy.deepcopy(c.life.sleep_report['cortical_tagged_replay'])));last=c.life.replay_events
        if ch.phase=='awake':break
    sleep_wall=time.perf_counter()-t0;after=state(c);post=weights(c)
    result=dict(seed=seed,mode=mode,before=before,after=after,train_n=len(train),loss_mean=float(np.mean(losses)),learned_hash=digest(learned),post_hash=digest(post),queue_remaining=len(c.life.replay),rest_ticks=i+1,mean_load=float(np.mean(loads)),sleep_wall_seconds=sleep_wall,report=copy.deepcopy(c.life.sleep_report),events=events,pretest=pretest,posttest=None,postablate=None,interference=None,transfer_shift=shifts(post,learned))
    if ch.phase=='awake':
        result.update(posttest=evaluate(c,test),postablate=evaluate(c,test,True))
        # Real contradictory learning, same training inputs with rotated class labels,
        # test cues held out. The complete readout also learns; no claim of isolated FF effect.
        original_decoder=c.spiking_language_loop.w_projector.clone()
        conflicting=[((k+1)%3,cue) for k,cue in train[:36]]
        loss2=learn_rows(c,conflicting,record=False)
        final=weights(c)
        old_test=evaluate(c,test);new_test=dict(old_test);new_test['correct']=sum(p==(k+1)%3 for p,(k,_) in zip(old_test['predictions'],test));new_test['accuracy']=new_test['correct']/len(test);new_test.pop('nll')
        new_decoder=c.spiking_language_loop.w_projector.clone()
        c.spiking_language_loop.w_projector.copy_(original_decoder)
        fixed_projector=evaluate(c,test)
        c.spiking_language_loop.w_projector.copy_(new_decoder)
        result['interference']=dict(completed=len(loss2),requested=len(conflicting),loss_mean=float(np.mean(loss2)) if loss2 else None,state=state(c),old_task=old_test,new_task=new_test,old_projector=fixed_projector,weight_shift=shifts(final,post),retained_slow_shift_from_initial=shifts(final,initial)['slow_l1'])
    result['seconds']=time.perf_counter()-start
    (ROOT/'results'/f'interference15_{seed}_{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(seed,mode,'DONE',result['rest_ticks'],last,result['report'],result['posttest'] and result['posttest']['accuracy'],result['interference'] and result['interference']['old_task']['accuracy'],flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2503,2609]);p.add_argument('--workers',type=int,default=3);p.add_argument('--modes',nargs='+',default=['capture','qualified','rest_only']);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(run15,[(s,m) for s in a.seeds for m in a.modes]))
    (ROOT/'results/interference_15.json').write_text(json.dumps(dict(runs=r,note='Synthetic task; subsequent label permutation intentionally contradictory; complete decoder learns. Diagnostic FF fast ablation is not physiological decay.'),indent=2,allow_nan=False))
