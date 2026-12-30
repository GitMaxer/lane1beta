import argparse,collections,dataclasses,json
from pathlib import Path
import torch
import torch.nn.functional as F
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from reader import _View
from registration import *
from pending import Registrar
# P58 fixture helpers loaded explicitly from sibling path by launcher.
import importlib.util
def import_p58(path):
    spec=importlib.util.spec_from_file_location('p58_fixture',path/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def score_view(bank,row,q,sdr,usage=None):
    v=_View(bank,(row,))
    if usage is not None:v.sdr_column_usage=usage.clone()
    out,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(v,q,sdr)
    req(len(info)==1 and v.last_top_pole_idx==0,'native singleton actual read')
    # Exact formula audit of native math; no selected score injection.
    cos=(v.w_ca3_attractors@F.normalize(q,p=2,dim=0)).clamp(min=0.)
    idf=1./torch.sqrt(v.sdr_column_usage)
    qw=F.normalize(sdr*idf+1e-8,p=2,dim=0)
    rw=v.w_ca3_sdr*idf
    drive=(rw@qw)/rw.norm(p=2,dim=1).clamp(min=1e-8)
    drive=torch.where(cos>.01,drive,torch.zeros_like(drive))
    overlap=(drive>.0125).float()
    rel=cos*(.30+.25*overlap)+.60*drive
    sal=1.+.15*torch.tanh(v.w_ca3_salience-1.)
    formula=(rel*sal).item()
    req(formula==float(info[0][0]),'exact native score formula mismatch')
    return {'row_vec':tsha(out),'score':float(info[0][0]),'cos':float(cos.item()),'sdr_drive':float(drive.item()),'salience_gate':float(sal.item())}

def disjoint_delta(sdr,row,delta):
    n=int(delta.count_nonzero());idx=torch.nonzero((sdr<1e-6)&(row==0)).reshape(-1)
    req(len(idx)>=n,'no matched disjoint sham positions')
    sham=torch.zeros_like(delta);sham[idx[:n]]=.25
    req(int(sham.count_nonzero())==n and float(sham.sum())==float(delta.sum()),'matched use-count sham')
    return sham

def fixture(p58,archive,held):
    if not held:
        text,ids=p58.archive_fixture(archive);dual='The young architect follows the young architect.'
        return [p58.declare('old',text,'young architect'),
           p58.declare('reversed','The architect young follows the old engineer.','architect young'),
           p58.declare('independent-event',text,'young architect',source_name='old'),
           p58.declare('repetition','The young young architect follows the old engineer.','young young architect'),
           p58.declare('dual-first',dual,'young architect',0,source_name='dual'),
           p58.declare('dual-second',dual,'young architect',1,source_name='dual'),
           p58.declare('different',text,'old engineer')]
    return [p58.declare('held-old','A patient nurse helps a tired teacher.','patient nurse'),
            p58.declare('held-partial1','A patient doctor helps a tired teacher.','patient doctor'),
            p58.declare('held-partial2','A tired nurse helps a patient doctor.','tired nurse'),
            p58.declare('held-distinct','A teacher helps a careful nurse.','careful nurse'),
            p58.declare('held-context','A patient nurse helps a careful nurse.','patient nurse')]

def run(p58_path,archive,assets):
    p58=import_p58(p58_path)
    req(p58.file_sha(p58_path/'registration.py')=='8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41','P58 registration source pin')
    req(p58.file_sha(p58_path/'run.py')=='4330e008663fe2e0e883e37c304c9f0cd832ee02cda11120db60c072c5705f1c','P58 fixture source pin')
    req(p58.file_sha(archive)==p58.PIN,'archive')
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
    import ziwago.cognition.language.parts.readout_math as mmod
    req(p58.file_sha(mmod.__file__)=='a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f','native read math pin')
    torch.set_num_threads(1)
    _init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tok=Tokenizer(*_worker_bpe_state())
    counters=collections.Counter();records=[]
    for seed,held in ((71,False),(72,False),(79,True),(83,True)):
        tag='held' if held else 'original'
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        reg=Registry()
        for r in fixture(p58,archive,held):reg.add(r)
        # Compare actual two native component owners; no shared mutable pilot scope.
        owner,stock=p58.init_bank(),p58.init_bank()
        s=Session(owner,reg,tok,enc);control=Session(stock,reg,tok,enc)
        transaction=Registrar(s);prior=[]
        for i,r in enumerate(fixture(p58,archive,held)):
            p=s.packet(r);q=s.anchor(p)
            prior_usage=owner.sdr_column_usage.clone()
            before=s.snapshot();assert owner.digest()==stock.digest()
            if i==1:
                fail=transaction.begin(owner,p)
                try:transaction.commit(owner,fail,authorize=True,inject_failure=True)
                except ValueError as ex:assert str(ex)=='injected failure after field assignments';counters[tag+'_rollback']+=1
                else:raise AssertionError('failed transaction committed')
                assert s.snapshot()==before
                canceled=transaction.begin(owner,p)
                try:transaction.commit(owner,dataclasses.replace(canceled),authorize=True)
                except ValueError:counters[tag+'_copied_stage_refused']+=1
                else:raise AssertionError('copied stage identity accepted')
                canceled.delta[0]+=.25
                try:transaction.commit(owner,canceled,authorize=True)
                except ValueError:counters[tag+'_mutated_usage_ledger_refused']+=1
                else:raise AssertionError('tampered usage ledger accepted')
                canceled.delta[0]-=.25
                canceled.stage.bank.sdr_column_usage[0]+=.25
                try:transaction.commit(owner,canceled,authorize=True)
                except ValueError:counters[tag+'_mutated_stage_bank_refused']+=1
                else:raise AssertionError('tampered stage accepted')
                canceled.stage.bank.sdr_column_usage[0]-=.25
                assert s.snapshot()==before
                transaction.cancel(owner,canceled)
                assert s.snapshot()==before;counters[tag+'_cancel']+=1
            pending=transaction.begin(owner,p)
            usage_sham=pending.stage.bank.sdr_column_usage
            assert s.snapshot()==before and torch.equal(owner.sdr_column_usage,prior_usage)
            counters[tag+'_pending_unchanged']+=1
            counters[tag+'_accounted_usage_columns']+=int(pending.delta.count_nonzero())
            # No installed new event, no authorized read while pending.
            try:s.scoped_read(owner,p,full_sdr=True)
            except ValueError:counters[tag+'_new_pending_read_refused']+=1
            else:raise AssertionError('pending row became authorized')
            try:transaction.commit(owner,pending,authorize=False)
            except ValueError:counters[tag+'_unauthorized_commit_refused']+=1
            else:raise AssertionError('missing commit permission')
            assert s.snapshot()==before
            # Stock immediate actual registration, same authorized fixture policy.
            _,stock_entry=control.register(stock,(p,p))
            for old in prior:
                op,row,admit_score=old
                qs=s.anchor(op);sd=ReadoutMath.compute_cortical_sdr2048(list(op.full_ids))
                pre=s.scoped_read(owner,op,full_sdr=True)
                audit_pre=score_view(owner,row,qs,sd)
                assert pre[2]==audit_pre['score']
                leaked=score_view(owner,row,qs,sd,usage_sham)
                current=control.scoped_read(stock,op,full_sdr=True)
                audit_stock=score_view(stock,row,qs,sd)
                req(leaked==audit_stock and current[2]==audit_stock['score'],'usage-only sham must reproduce append scores/terms')
                sham=disjoint_delta(sd,owner.w_ca3_sdr[row],pending.delta)
                disjoint=score_view(owner,row,qs,sd,prior_usage+sham)
                pending_read=s.scoped_read(owner,op,full_sdr=True)
                req(pending_read==pre and s.snapshot()==before,'pending changed old score')
                req(audit_pre['row_vec']==leaked['row_vec']==disjoint['row_vec'] and audit_pre['cos']==leaked['cos'] and audit_pre['salience_gate']==leaked['salience_gate'],'usage-only localization')
                req(disjoint==audit_pre,'matched disjoint-use sham changed score')
                counters[tag+'_old_comparisons']+=1;counters[tag+'_pending_exact']+=1
                counters[tag+'_usage_only_sham_equals_immediate']+=1;counters[tag+'_disjoint_sham_exact']+=1
                counters[tag+'_immediate_score_changed']+=int(pre[2]!=current[2])
                counters[tag+'_cumulative_score_changed_from_admission']+=int(admit_score!=current[2])
                counters[tag+'_sdr_drive_changed']+=int(audit_pre['sdr_drive']!=leaked['sdr_drive'])
                counters[tag+'_old_row_vector_exact']+=int(pre[:2]==current[:2])
                rec=dict(seed=seed,held=held,new_row=i,old_row=row,pre=audit_pre,usage_only=leaked,disjoint=disjoint,
                         pending_score=pending_read[2],immediate_score=current[2],
                         usage_cols=int(pending.delta.count_nonzero()),
                         usage_overlap_query=int(((pending.delta!=0)&(sd>1e-6)).sum()),
                         usage_overlap_row=int(((pending.delta!=0)&(owner.w_ca3_sdr[row]!=0)).sum()))
                records.append(rec)
            e=transaction.commit(owner,pending,authorize=True)
            req(e.row==stock_entry.row and owner.digest()==stock.digest(),'committed bank parity immediate control')
            counters[tag+'_commit_exact_stock']+=1
            # Commit changes global usage exactly once: no perpetual normalization freeze.
            for op,row,admit_score in prior:
                qs=s.anchor(op);sd=ReadoutMath.compute_cortical_sdr2048(list(op.full_ids))
                committed=s.scoped_read(owner,op,full_sdr=True)
                actual=control.scoped_read(stock,op,full_sdr=True)
                assert committed==actual
                pinned=score_view(owner,row,qs,sd,usage=prior_usage)
                # Same old initial singleton score from earlier recorded pre view.
                rec=next(z for z in reversed(records) if z['seed']==seed and z['new_row']==i and z['old_row']==row)
                req(pinned==rec['pre'],'stale pinned score view does not restore prior arithmetic')
                counters[tag+'_committed_old_exact_stock']+=1
                counters[tag+'_postcommit_pinned_view_exact_pre']+=1
                counters[tag+'_postcommit_actual_score_changed']+=int(committed[2]!=rec['pre']['score'])
            committed_snapshot=s.snapshot()
            try:transaction.commit(owner,pending,authorize=True)
            except ValueError:counters[tag+'_replay_commit_refused']+=1
            else:raise AssertionError('pending replay committed twice')
            assert s.snapshot()==committed_snapshot
            prior.append((p,e.row,s.scoped_read(owner,p,full_sdr=True)[2]))
        # stale pending on actual Registry epoch change using newly enrolled event
        new=p58.declare('stale-probe','A distinct lantern moves.','distinct lantern')
        reg.add(new);p=s.packet(new);pending=transaction.begin(owner,p);before=s.snapshot()
        reg.revoke(new.occurrence_id)
        try:transaction.commit(owner,pending,authorize=True)
        except ValueError:counters[tag+'_stale_pending_refused']+=1
        else:raise AssertionError('revoked pending event committed')
        assert s.snapshot()[:-1]==before[:-1];transaction.discard_stale()
    for tag,n,old in [('original',14,42),('held',10,20)]:
        for key,v in {'pending_unchanged':n,'new_pending_read_refused':n,'unauthorized_commit_refused':n,
                      'old_comparisons':old,'pending_exact':old,'usage_only_sham_equals_immediate':old,'disjoint_sham_exact':old,
                      'old_row_vector_exact':old,'commit_exact_stock':n,'committed_old_exact_stock':old,
                      'postcommit_pinned_view_exact_pre':old,'replay_commit_refused':n,'rollback':2,'cancel':2,'stale_pending_refused':2,'copied_stage_refused':2,'mutated_usage_ledger_refused':2,'mutated_stage_bank_refused':2}.items():
            req(counters[tag+'_'+key]==v,'changed qualification '+tag+key)
    return dict(scope='actual native registration/readout component pending append; no W/tick/Flat authority or permanent freeze',torch=torch.__version__,counts=dict(counters),records=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p58',type=Path);p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.p58,a.archive,a.assets),indent=2,sort_keys=True)+'\n')
