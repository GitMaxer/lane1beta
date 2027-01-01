import argparse,collections,importlib.util,json
from pathlib import Path
import torch
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from ziwago.core.sdr import CompositionalVSABPEEncoder
from registration import *
from pending import Registrar
from impact import inspect_transition,veto,ranked

def imported(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def challenge(p58):
    # Frozen before run: exact q aliases, partial lexical overlap and different spans,
    # full source context contains a prospective rival. Labels are source fixture declarations.
    return [p58.declare('held-anchor','A gentle nurse helps a careful doctor.','gentle nurse'),
            p58.declare('held-partial','A gentle doctor helps a careful nurse.','gentle doctor'),
            p58.declare('held-reordered','A nurse gentle helps a careful doctor.','nurse gentle'),
            p58.declare('held-other-context','A patient nurse helps a gentle doctor.','patient nurse'),
            p58.declare('held-independent','A gentle nurse helps a careful doctor.','gentle nurse',source_name='held-anchor'),
            p58.declare('held-different','A station manager visits a patient nurse.','station manager')]

def aggregate(c,tag,rs):
    for r in rs:
        c[tag+'_old_queries']+=1
        c[tag+'_protected_before']+=int(r['protected'])
        c[tag+'_unprotected_before']+=int(not r['protected'])
        c[tag+'_pre_bare_selected_correct']+=int(r['pre']['winner']==r['row'])
        c[tag+'_pre_bare_selected_tied']+=int(r['pre']['winner']==r['row'] and not r['protected'])
        c[tag+'_pre_bare_wrong_row']+=int(r['pre']['winner'] is not None and r['pre']['winner']!=r['row'])
        c[tag+'_pre_bare_no_match']+=int(r['pre']['winner'] is None)

        c[tag+'_protected_lost_full']+=int(r['lost'])
        c[tag+'_protected_lost_usage_only']+=int(r['protected'] and not r['usage_only']['unique_winner'])
        c[tag+'_protected_lost_competition_only']+=int(r['protected'] and not r['competition_only']['unique_winner'])
        c[tag+'_full_winner_changed']+=int(r['pre']['winner']!=r['full']['winner'])
        c[tag+'_usage_only_winner_changed']+=int(r['pre']['winner']!=r['usage_only']['winner'])
        c[tag+'_competition_only_winner_changed']+=int(r['pre']['winner']!=r['competition_only']['winner'])
        c[tag+'_joint_only_winner_changed']+=int(r['pre']['winner']==r['usage_only']['winner']==r['competition_only']['winner'] and r['pre']['winner']!=r['full']['winner'])
        c[tag+'_threshold_lost']+=int(r['pre']['winner'] is not None and r['full']['winner'] is None)
        c[tag+'_protected_margin_lost']+=int(r['protected'] and not r['full']['unique_winner'])
        c[tag+'_old_score_arrays_changed_usage']+=int(r['pre']['score']!=r['usage_only']['score'])
        c[tag+'_usage_only_exact_full_old_scores']+=int(r['full_old_scores_equal_usage_only'])
        c[tag+'_usage_only_exact_full_old_cos']+=int(r['full_old_cos_equal_usage_only'])
        c[tag+'_dependency_candidates']+=len(r['deps'])
        c[tag+'_dependency_changed_scores']+=len(r['changed_old_scores'])
        c[tag+'_dependency_false_negative']+=len(r['false_negative_deps'])
        c[tag+'_dependency_false_positive']+=len(set(r['deps'])-set(r['changed_old_scores']))

def run(p58_path,p64_path,archive,assets):
    p58=imported(p58_path,'p58_run_fixture');p64=imported(p64_path,'p64_run_fixture')
    req(p58.file_sha(p58_path/'registration.py')=='8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41','P58 registration pin')
    req(p58.file_sha(p58_path/'run.py')=='4330e008663fe2e0e883e37c304c9f0cd832ee02cda11120db60c072c5705f1c','P58 fixture pin')
    req(p58.file_sha(p64_path/'pending.py')=='95d30efd1dda1a683ca0b8ce9907a825fac1ba6db904ea590684f33eeea6ecf0','P64 pending source pin')
    req(p58.file_sha(p64_path/'run.py')=='b35f661687d42fe79cc34d7b2a1498783ed929932b207891f99cced80eb6009d','P64 fixture pin')
    import pilot_scope,reader,writer,pole_witness,ziwago.cognition.language.parts.banks as bmod,ziwago.core.sdr as smod,ziwago.app.tokenizer as tokmod
    pins={pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
          reader.__file__:'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
          writer.__file__:'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',
          pole_witness.__file__:'10479c2876abd2895d9045cdd2506b8ad8bfd416192063b3b67d97d743827f4f',
          bmod.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',
          smod.__file__:'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
          tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
          assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
          assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    req(all(p58.file_sha(p)==h for p,h in pins.items()),'pinned source/assets')

    req(p58.file_sha(archive)==p58.PIN,'archive')
    import ziwago.cognition.language.parts.readout_math as mmod
    req(p58.file_sha(mmod.__file__)=='a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f','read math pin')
    _init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tok=Tokenizer(*_worker_bpe_state())
    torch.set_num_threads(1)
    c=collections.Counter();details=[];attempts=[]
    for seed,held in ((71,False),(72,False),(101,True),(107,True)):
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        events=challenge(p58) if held else p64.fixture(p58,archive,False)
        for guard in (False,True):
            tag=('held' if held else 'original')+('_guard' if guard else '_shadow')
            reg=Registry()
            for r in events:reg.add(r)
            bank=p58.init_bank();s=Session(bank,reg,tok,enc)
            registrar=Registrar(s);prior=[]
            for i,r in enumerate(events):
                p=s.packet(r);before=s.snapshot()
                stage=registrar.begin(bank,p);assert s.snapshot()==before
                rs=inspect_transition(s,stage,prior)
                aggregate(c,tag,rs);c[tag+'_attempts']+=1
                reasons=veto(rs)
                c[tag+'_candidate_veto_report']+=int(bool(reasons))
                c[tag+'_no_protected_old_witness']+=int(not any(z['protected'] for z in rs))
                c[tag+'_disjoint_sham_exact']+=len(rs)
                for x in rs:
                    details.append(dict(seed=seed,held=held,guard=guard,proposed_event=r.occurrence_id,new_row=stage.stage.row,**x))
                if guard and reasons:
                    registrar.cancel(bank,stage)
                    req(s.snapshot()==before,'veto mutated committed owner')
                    c[tag+'_refused']+=1;c[tag+'_refusal_exact']+=1
                    attempts.append(dict(seed=seed,held=held,guard=guard,event=r.occurrence_id,action='refused',veto=reasons,admitted_old_rows=len(prior),protected=sum(z['protected'] for z in rs)))
                    continue
                new=registrar.commit(bank,stage,authorize=True);c[tag+'_committed']+=1
                for op,row in prior:
                    old=next(x for x in rs if x['row']==row)
                    actual=s.scoped_read(bank,op,full_sdr=True)
                    req(actual[0]==row,'committed actual scoped old row changed')
                    req(actual[1]==tsha(bank.w_ca3_attractors[row]),'committed source-selected vector changed')
                    c[tag+'_committed_scoped_row_exact']+=1
                    q=s.anchor(op);sd=ReadoutMath.compute_cortical_sdr2048(list(op.full_ids))
                    req(ranked(bank,q,sd,protected_row=row)==old['full'],'actual committed read differs from preview')
                    c[tag+'_committed_preview_parity']+=1
                    if guard and old['protected']:req(old['full']['unique_winner'],'guard violated protected old unrestricted read')
                attempts.append(dict(seed=seed,held=held,guard=guard,event=r.occurrence_id,action='committed',veto=reasons,admitted_old_rows=len(prior),protected=sum(z['protected'] for z in rs)))
                prior.append((p,new.row))
            c[tag+'_final_rows']+=len(prior)
            req(len(bank.w_ca3_attractors)==len(prior),'final bank count')
            if guard:
                # Any old protected source revision change invalidates staged decision.
                extra=p58.declare('posthoc-stale','A winter lantern moves.','winter lantern');reg.add(extra)
                p=s.packet(extra);stage=registrar.begin(bank,p);pre=s.snapshot()
                reg.revoke(prior[0][0].receipt.occurrence_id)
                try:registrar.commit(bank,stage,authorize=True)
                except ValueError:c[tag+'_old_receipt_epoch_change_refused']+=1
                else:raise AssertionError('stale old protected panel committed')
                assert s.snapshot()[:-1]==pre[:-1]
                registrar.discard_stale()
    for tag,expected in {
        'original_shadow':{'attempts':14,'committed':14,'old_queries':42,'protected_before':2,'protected_lost_full':2,'full_winner_changed':15,'usage_only_winner_changed':8,'competition_only_winner_changed':23,'dependency_false_negative':0},
        'original_guard':{'attempts':14,'committed':4,'refused':10,'refusal_exact':10,'old_queries':12,'old_receipt_epoch_change_refused':2},
        'held_shadow':{'attempts':12,'committed':12,'old_queries':30,'protected_before':16,'protected_lost_full':2,'full_winner_changed':4,'usage_only_winner_changed':0,'competition_only_winner_changed':4,'dependency_false_negative':0},
        'held_guard':{'attempts':12,'committed':8,'refused':4,'refusal_exact':4,'old_queries':22,'old_receipt_epoch_change_refused':2}
    }.items():
        for k,v in expected.items():req(c[tag+'_'+k]==v,'changed qualification '+tag+k)
    return dict(scope='actual multirow native CA3 component top-k; no trained full owner, teacher or physiology',torch=torch.__version__,counts=dict(c),attempts=attempts,reads=details)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p58',type=Path);p.add_argument('p64',type=Path);p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.p58,a.p64,a.archive,a.assets),indent=2,sort_keys=True)+'\n')
