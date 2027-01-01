import argparse,collections,dataclasses,importlib.util,json
from pathlib import Path
import torch
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from ziwago.core.sdr import CompositionalVSABPEEncoder
from registration import *
from typed import *
from impact import ranked

def imported(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def source_declarations(pairs):
    out=[]
    for i,(agent,recipient) in enumerate(pairs):
        raw=f'agent: {agent}; recipient: {recipient}.';m=PAT.fullmatch(raw.encode())
        for j,r in enumerate(KINDS):
            start,end=m.span(j+1);o=LiteralOccurrence(f'p69:{i}:{r}',f'pair-{i}',0,f'{i}:{r}',raw.encode(),start,end,r,'explicit-field-v1',m.group(j+1).decode())
            literal_type(o);out.append((i,o))
    return out

def view(s,stats,p):
    role,local,wrong=stats.typed_view(p);entry=s._entries[p.scope_key];row=entry.row
    authorized=s.scoped_read(s.owner,p,full_sdr=True)
    req(authorized[0]==row,'source row changed')
    q=s.anchor(p);sd=ReadoutMath.compute_cortical_sdr2048(list(p.full_ids))
    singleton=s.owner.clone([row])
    ids=[i for i,(r,_,_) in stats.entries.items() if r==role]
    req(row in ids,'missing authorized type row')
    subset=s.owner.clone(ids);local_row=ids.index(row)
    result={'row':row,'role':role,'scoped_native':authorized,'singleton':{},'role_group':{}}
    for mode,u in (('global',s.owner.sdr_column_usage),('typed',local),('deranged',wrong)):
        one=ranked(singleton,q,sd,usage=u,protected_row=0)
        group=ranked(subset,q,sd,usage=u,protected_row=local_row)
        winner=None if group['winner'] is None else ids[group['winner']]
        result['singleton'][mode]=one['row_score']
        result['role_group'][mode]=dict(winner=winner,unique=group['unique_winner'],margin=group['margin'],row_score=group['row_score'],scores=group['score'],top_rows=[ids[i] for i in group['top_rows']])
    req(result['singleton']['global']==authorized[2],'actual scoped/global score mismatch')
    return result

def run(p58_path,p67_path,assets):
    p58=imported(p58_path,'p58_fixture')
    req(p58.file_sha(p58_path/'registration.py')=='8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41','P58 registration source')
    req(p58.file_sha(p58_path/'run.py')=='4330e008663fe2e0e883e37c304c9f0cd832ee02cda11120db60c072c5705f1c','P58 fixture source')
    import pilot_scope,reader,writer,pole_witness,ziwago.cognition.language.parts.banks as bmod,ziwago.core.sdr as smod,ziwago.app.tokenizer as tokmod,ziwago.cognition.language.parts.readout_math as mmod
    pins={pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
          reader.__file__:'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
          writer.__file__:'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',
          pole_witness.__file__:'10479c2876abd2895d9045cdd2506b8ad8bfd416192063b3b67d97d743827f4f',
          bmod.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',
          smod.__file__:'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
          tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
          mmod.__file__:'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f',
          assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
          assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    req(all(p58.file_sha(p)==h for p,h in pins.items()),'pinned source/assets')
    import impact
    req(Path(impact.__file__).resolve()==(p67_path/'impact.py').resolve() and p58.file_sha(p67_path/'impact.py')=='d67b9814866842bf484c57d20deb266dfd4464f143701aacb770472044e3b9be','exact prior impact source pin')
    torch.set_num_threads(1)
    _init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tok=Tokenizer(*_worker_bpe_state())
    primary=[('gentle nurse','careful doctor'),('careful doctor','gentle nurse'),('young nurse','careful architect'),('young architect','gentle nurse'),('gentle doctor','young nurse'),('careful nurse','young doctor')]
    held=[('patient tutor','quiet singer'),('quiet singer','patient tutor'),('station clerk','quiet tutor'),('quiet clerk','station singer'),('patient singer','quiet tutor'),('station tutor','patient clerk')]
    c=collections.Counter();records=[];ledger_rows=[];paired=[]
    for seed,held_flag in ((71,False),(72,False),(131,True),(137,True)):
        tag='held' if held_flag else 'primary';events=source_declarations(held if held_flag else primary)
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        reg=Registry()
        for _,r in events:reg.add(r)
        s=Session(p58.init_bank(),reg,tok,enc);stats=TypedStats(s);prior=[]
        for i,(pair,r) in enumerate(events):
            p=s.packet(r);typ=literal_type(r)
            sham=KINDS[1-KINDS.index(typ)] if pair%2==1 else typ
            before={op.witness:view(s,stats,op) for op in prior}
            if i%2==0:pair_pre=before;pair_old=tuple(prior)
            old_usage=s.owner.sdr_column_usage.clone()
            status,e=s.register(s.owner,(p,p));assert status=='APPEND'
            global_digest=s.owner.digest()
            snapshot_stats=stats.snapshot()
            if i==0:
                try:stats.note(p,e,old_usage+1.,deranged_type=sham)
                except ValueError:c[tag+'_wrong_ledger_delta_refused']+=1
                else:raise AssertionError('bad usage delta accepted')
                assert stats.snapshot()==snapshot_stats
            stats.note(p,e,old_usage,deranged_type=sham)
            snap=stats.snapshot()
            try:stats.note(p,e,old_usage,deranged_type=sham)
            except ValueError:c[tag+'_duplicate_ledger_refused']+=1
            else:raise AssertionError('duplicate usage accepted')
            assert stats.snapshot()==snap
            req(s.owner.digest()==global_digest,'typed accounting rewrote committed native global usage')
            c[tag+'_global_usage_exact']+=1
            if i%2==1:
                req(stats.count==stats.wrong_count,'deranged local count mismatch at balanced checkpoint')
                c[tag+'_matched_count_checkpoints']+=1
                c[tag+'_matched_mass_checkpoints']+=int(stats.mass==stats.wrong_mass)
            ledger_rows.append(dict(seed=seed,held=held_flag,index=i,role=typ,deranged_type=sham,counts=dict(stats.count),wrong_counts=dict(stats.wrong_count),mass=dict(stats.mass),wrong_mass=dict(stats.wrong_mass)))
            for op in prior:
                pre=before[op.witness];post=view(s,stats,op)
                req(pre['scoped_native'][:2]==post['scoped_native'][:2],'native source row vector changed')
                relation='same' if pre['role']==typ else 'cross'
                k=tag+'_'+relation
                c[k+'_old_queries']+=1
                for mode in ('global','typed','deranged'):
                    delta=post['singleton'][mode]-pre['singleton'][mode]
                    c[k+'_'+mode+'_score_changed']+=int(delta!=0)
                    c[k+'_'+mode+'_winner_changed']+=int(pre['role_group'][mode]['winner']!=post['role_group'][mode]['winner'])
                    c[k+'_'+mode+'_unique_lost']+=int(pre['role_group'][mode]['unique'] and not post['role_group'][mode]['unique'])
                    if relation=='cross' and mode=='typed':
                        req(pre['singleton'][mode]==post['singleton'][mode] and pre['role_group'][mode]==post['role_group'][mode],'cross-type typed view drift')
                    if post['role_group'][mode]['winner']==post['row']:c[k+'_'+mode+'_role_group_row_correct']+=1
                records.append(dict(seed=seed,held=held_flag,new_event=r.occurrence_id,new_role=typ,deranged_assignment=sham,relation=relation,old_event=op.receipt.occurrence_id,
                                    paired_checkpoint=i%2==1,mass_matched=stats.mass==stats.wrong_mass,pre=pre,post=post))
            if i%2==1:
                req(stats.count==stats.wrong_count and stats.mass==stats.wrong_mass,'balanced two-role checkpoint mass/count mismatch')
                for op in pair_old:
                    now=view(s,stats,op);prev=pair_pre[op.witness]
                    c[tag+'_balanced_pair_old_queries']+=1
                    for mode in ('global','typed','deranged'):
                        c[tag+'_balanced_pair_'+mode+'_score_changed']+=int(now['singleton'][mode]!=prev['singleton'][mode])
                        c[tag+'_balanced_pair_'+mode+'_winner_changed']+=int(now['role_group'][mode]['winner']!=prev['role_group'][mode]['winner'])
                    paired.append(dict(seed=seed,held=held_flag,pair=pair,old_event=op.receipt.occurrence_id,pre=prev,post=now))
            req(s.owner.digest()==global_digest,'detached typed read mutated global owner')
            prior.append(p)
        # Native-global counter perturbation must invalidate the diagnostic ledger.
        usage=s.owner.sdr_column_usage.clone();s.owner.sdr_column_usage[0]+=.25
        try:stats.typed_view(prior[0])
        except ValueError as ex:
            assert str(ex)=='typed usage ledger stale';c[tag+'_stale_global_counter_refused']+=1
        else:raise AssertionError('stale typed ledger remained active')
        s.owner.sdr_column_usage.copy_(usage)
        assert s.owner.digest()==global_digest
        unknown=LiteralOccurrence('unknown-type','unknown',0,'unknown-occ',b'other: unknown object.',7,21,'OTHER','explicit-field-v1','unknown object')
        spoof=dataclasses.replace(events[0][1],scope='spoofed-type',source_id='spoof',occurrence_id='spoof-occ',role='RECIPIENT')
        for bad in (unknown,spoof):
            reg.add(bad);snapshot=s.snapshot();p=s.packet(bad)
            try:stats.typed_view(p)
            except ValueError:c[tag+'_unknown_or_spoof_refused']+=1
            else:raise AssertionError('unsupported type admitted')
            assert s.snapshot()==snapshot
    for tag in ('primary','held'):
        for k,v in {'global_usage_exact':24,'matched_count_checkpoints':12,'cross_old_queries':72,'same_old_queries':60,
                    'cross_typed_score_changed':0,'cross_typed_winner_changed':0,'unknown_or_spoof_refused':4,'wrong_ledger_delta_refused':2,'duplicate_ledger_refused':24,'balanced_pair_old_queries':60,'stale_global_counter_refused':2}.items():
            req(c[tag+'_'+k]==v,'changed qualification '+tag+k)
    return dict(scope='actual native role-group read math on detached normalization stats, never active source authority or physical readout',torch=torch.__version__,counts=dict(c),ledger=ledger_rows,reads=records,balanced_pair_reads=paired)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p58',type=Path);p.add_argument('p67',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.p58,a.p67,a.assets),indent=2,sort_keys=True)+'\n')
