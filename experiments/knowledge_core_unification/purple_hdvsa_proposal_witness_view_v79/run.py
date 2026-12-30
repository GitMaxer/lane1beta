import argparse,collections,dataclasses,gzip,hashlib,importlib.util,json
from pathlib import Path
import torch
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state,_GPT2_BYTE_DECODER
from ziwago.core.sdr import CompositionalVSABPEEncoder
from registration import *
from typed import TypedStats,KINDS
from adapter import *

def imported(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def native_source_pins(p58,archive,assets):
    import pilot_scope,reader,writer,pole_witness,ziwago.cognition.language.parts.banks as bmod,ziwago.core.sdr as smod,ziwago.app.tokenizer as tokmod,ziwago.cognition.language.parts.readout_math as mmod
    pins={archive:p58.PIN,pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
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

def role_sites(ids,family,p75):
    # Independent evaluator locations from archive fixture declared source grammar.
    # This never enters P75 proposal.
    if p75.ACT[family] in ids:
        i=ids.index(p75.ACT[family]);return dict(AGENT=tuple(range(1,i)),RECIPIENT=tuple(range(i+2,len(ids)-1)))
    i=ids.index(318);req(ids[i:i+4]==(318,p75.PASS[family],416,262),'independent source evidence')
    return dict(AGENT=tuple(range(i+4,len(ids)-1)),RECIPIENT=tuple(range(1,i)))
def unique_sites(ids,needle):
    hits=[tuple(range(i,i+len(needle))) for i in range(len(ids)-len(needle)+1) if ids[i:i+len(needle)]==needle]
    req(len(hits)==1,'ambiguous fixture external span location');return hits[0]
def enrollment(tokenizer,name,raw,ids,role,sites,origin):
    raw=raw.encode();req(tokenizer.ids(raw)==ids,'exact archived BPE')
    chunks=[bytes(_GPT2_BYTE_DECODER[c] for c in tokenizer.reverse[t]) for t in ids]
    req(b''.join(chunks)==b' '+raw,'source bytes exact')
    a=sum(map(len,chunks[:sites[0]]));b=sum(map(len,chunks[:sites[-1]+1]))
    span=(b' '+raw)[a:b];trim=span.strip(b' \t\r\n')
    left=len(span)-len(span.lstrip(b' \t\r\n'));right=len(span)-len(span.rstrip(b' \t\r\n'))
    start=a+left-1;end=b-right-1
    r=LiteralOccurrence('p79:'+name,'src:'+name.split(':')[0],0,name,raw,start,end,role,'archive-typed-role',trim.decode())
    actual_sites,actual_ids=tokenizer.prove(r,ids)
    req(actual_sites==sites and actual_ids==tuple(ids[i] for i in sites),'independent occurrence site binding')
    return EnrolledRole(r,ids,sites,actual_ids,origin)
def choose_sources(raw,p75,tokenizer):
    source={};equiv=collections.defaultdict(set);swaps=collections.defaultdict(set)
    for x in raw['results']:
        f=x['family']
        if f>=2:continue
        row=x['raw_guard']['rows'];pair=tuple(sorted(tuple(z['ids']) for z in row))
        for z in row:source[tuple(z['ids'])]=z['text']
        if x['kind']=='equivalent':equiv[f].add(pair)
        elif x['kind']=='role_swap_active':swaps[f].add(pair)
    positive=[];seen=set()
    # Frozen lexical order: first two equivalent pairs per family, then
    # first active reversal pair per family; independent dedup.
    for family in (0,1):
        for kind,groups,n in [('equivalent',equiv,2),('role_swap_active',swaps,1)]:
            for pair in sorted(groups[family])[:n]:
                for ids in pair:
                    if ids in seen:continue
                    seen.add(ids);positive.append((family,kind,source[ids],ids))
    # Extra legitimate repeated identical source token spans at different sites.
    repeated='The doctor follows the doctor.';positive.append((0,'synthetic_same_literal',repeated,tokenizer.ids(repeated.encode())))
    entries=[];sequences=[]
    for i,(family,kind,text,ids) in enumerate(positive):
        truth=role_sites(ids,family,p75)
        for role,sites in truth.items():
            e=enrollment(tokenizer,f'{i}:{role}',text,ids,role,sites,'independent archive role annotation' if kind!='synthetic_same_literal' else 'separately supplied repeated-literal fixture')
            entries.append(e);sequences.append((i,e))
    neg=[]
    for kind in ('unknown_predicate','unseen_equivalent'):
        x=next(z for z in raw['results'] if z['kind']==kind and z['family']==0 and not z['reverse'])
        old,alt=x['raw_guard']['rows'];truth=p75.evaluator(tuple(old['ids']),0)
        ids=tuple(alt['ids'])
        for role,span in truth.items():
            e=enrollment(tokenizer,kind+':'+role,alt['text'],ids,role,unique_sites(ids,span),'independent paired source fixture role')
            entries.append(e);neg.append((kind,e))
    x=next(z for z in raw['results'] if z['family']==2 and z['kind']=='exact')
    z=x['raw_guard']['rows'][0];ids=tuple(z['ids'])
    for role,sites in role_sites(ids,2,p75).items():
        e=enrollment(tokenizer,'withheld-verb:'+role,z['text'],ids,role,sites,'independent withheld family source fixture role')
        entries.append(e);neg.append(('withheld_verb',e))
    return positive,entries,sequences,neg
def run(p58_path,p69_path,p75_path,archive,assets):
    p58=imported(p58_path,'p58_fixture');p75=imported(p75_path,'p75_fixture')
    native_source_pins(p58,archive,assets)
    req(p58.file_sha(p58_path/'registration.py')=='8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41','P58 adapter pin')
    req(p58.file_sha(p69_path/'typed.py')=='dd0844ddc033c594a2da8f5721a6fde203421f7cddcd9b8a74892f71d947f46b','P69 typed pin')
    req(p58.file_sha(p69_path/'run.py')=='4043f278a0707f830e84ef65fa950102e359a20bf012418f9447b652ec1a44e6','P69 fixture pin')
    req(p58.file_sha(p75_path/'model.py')=='2c16011f1b035d00822462a75851f6d901850042066363bd0bc04c41258171ea','P75 model pin')
    req(p58.file_sha(p75_path/'run.py')=='aa616770699fe5d22ee1599bcfac004088f10febf3bb3eb814dc47dc86ee2ef4','P75 run pin')
    import impact
    req(p58.file_sha(impact.__file__)=='d67b9814866842bf484c57d20deb266dfd4464f143701aacb770472044e3b9be','actual P67 read math pin')
    req(Path(__import__('typed').__file__).resolve()==(p69_path/'typed.py').resolve(),'P69 exact schema location')
    req(Path(p75.__file__).resolve()==(p75_path/'run.py').resolve(),'P75 source location')
    torch.set_num_threads(1)
    _init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tokenizer=Tokenizer(*_worker_bpe_state())
    raw=json.load(gzip.open(archive));positive,entries,sequences,neg=choose_sources(raw,p75,tokenizer)
    cals=raw['calibration'];samples=[]
    for fam in (0,1):
        m=next(z for z in cals[0]['maps'][fam] if len(z['source'])==6);samples.append((m['source'],m['destination']))
    forbidden=set(t for word in ('and','or','not',',',';','!','?','actually','Actually','then','but') for t in tokenizer.ids(word.encode()))
    grammar=p75.Grammar(samples,forbidden)
    fit,cal,fitwords,known=p75.source_examples(cals[0],grammar)
    c=collections.Counter();records=[];paired=[];calibration=[]
    for seed in (71,72):
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        model=p75.RoleHDC(enc,grammar,seed,'structural');model.fit(fit);calibration.append(dict(seed=seed,kind='valid',**model.calibrate(cal)))
        wrong=p75.RoleHDC(enc,grammar,seed,'structural')
        inverted=lambda examples:[(f,tuple(KINDS[1-KINDS.index(r)] for r in labels)) for f,labels in examples]
        wrong.fit(inverted(fit));calibration.append(dict(seed=seed,kind='inverted',**wrong.calibrate(inverted(cal))))
        reg=Registry()
        for e in entries:reg.add(e.receipt)
        owner=p58.init_bank();s=Session(owner,reg,tokenizer,enc);stats=ArchiveTypedStats(s,Evidence(entries))
        gate=Gate(s,stats,PositionedProposal(grammar,model,known));badgate=Gate(s,stats,PositionedProposal(grammar,wrong,known))
        prior=[]
        for i,(group,e) in enumerate(sequences):
            p=s.packet(e.receipt)
            # Held whole noun spans not observed in fit/cal (same literal fixture
            # uses independently declared archive-held doctor, not fit nouns).
            req(e.ids not in fitwords,'positive held role overlaps fit/cal noun')
            before=s.snapshot();before_stats=stats.snapshot()
            assert gate.read(owner,p)['status']=='REFUSED'
            assert s.snapshot()==before and stats.snapshot()==before_stats
            c['known_proposal_unregistered_row_refused']+=1
            prev={op.witness:gate.read(owner,op) for op in prior}
            if i%2==0:pair_pre=prev;pair_old=tuple(prior)
            old_usage=owner.sdr_column_usage.clone()
            _,entry=s.register(owner,(p,p))
            typ=e.receipt.role
            masses=[int(ReadoutMath.compute_cortical_sdr2048(list(item.ids),normalize=False).count_nonzero()) for g,item in sequences if g==group]
            req(len(masses)==2,'two independent source role declarations')
            deranged=KINDS[1-KINDS.index(typ)] if group%2 and masses[0]==masses[1] else typ
            stats.note(p,entry,old_usage,deranged_type=deranged)
            c['actual_global_usage_accounted']+=1
            c['native_registered_fixture_rows']+=1
            before=s.snapshot();before_stats=stats.snapshot()
            valid=gate.read(owner,p)
            req(valid['status']=='TYPED_DIAGNOSTIC' and not valid['execution_permitted'] and valid['row']==entry.row,'valid witness-gated type view')
            c['valid_gated_type_views']+=1
            if positive[group][1]=='synthetic_same_literal':c['same_lexical_different_sites_admitted']+=1
            wrong_result=badgate.read(owner,p);req(wrong_result['status']=='REFUSED' and 'mismatch' in wrong_result['reason'],'coherent inversion should refuse against independent role')
            c['inverted_role_proposal_refused']+=1
            # Actual unchanged source owner + independent witness needed despite correct suggestion.
            bad=dataclasses.replace(p,sites=p.sites[::-1],selected_ids=p.selected_ids[::-1])
            if bad!=p:
                assert gate.read(owner,bad)['status']=='REFUSED';c['mismatched_sites_refused']+=1
            req(s.snapshot()==before and stats.snapshot()==before_stats,'read gate mutation')
            for op in prior:
                post=gate.read(owner,op);base=prev[op.witness]
                req(base['status']==post['status']=='TYPED_DIAGNOSTIC' and base['row']==post['row'] and base['anchor']==post['anchor'],'prior actual scoped row/anchor changed')
                rel='same' if op.receipt.role==typ else 'cross'
                c[rel+'_old_views']+=1
                for m in ('global','typed','deranged'):
                    c[rel+'_'+m+'_changed']+=int(base['scores'][m]!=post['scores'][m])
                if rel=='cross':req(base['scores']['typed']==post['scores']['typed'],'cross type view changed')
                records.append(dict(seed=seed,old=op.receipt.occurrence_id,new=p.receipt.occurrence_id,relation=rel,pre=base['scores'],post=post['scores']))
            if i%2==1:
                req(stats.count==stats.wrong_count and stats.mass==stats.wrong_mass,'paired typed/deranged count+mass parity')
                c['matched_role_pair_checkpoints']+=1
                c['matched_role_pair_swapped']+=int(deranged!=typ)
                for op in pair_old:
                    a=pair_pre[op.witness];z=gate.read(owner,op)
                    req(a['status']==z['status']=='TYPED_DIAGNOSTIC' and a['row']==z['row'],'matched pair row')
                    c['matched_pair_old_views']+=1
                    for m in ('global','typed','deranged'):c['matched_pair_'+m+'_changed']+=int(a['scores'][m]!=z['scores'][m])
                    paired.append(dict(seed=seed,group=group,old=op.receipt.occurrence_id,pre=a['scores'],post=z['scores']))
            prior.append(p)
        # No unsupported source gets a typed read or registered row; witness current
        # but role proposal unsupported. Unknown lexical relation held separately.
        before=s.snapshot();base_stats=stats.snapshot();read_calls=gate.scope_reads;math_calls=gate.typed_math
        for kind,e in neg:
            p=s.packet(e.receipt);req(reg.current(e.receipt),'negative external role witness current')
            ans=gate.read(owner,p)
            req(ans['status']=='REFUSED' and 'proposal' in ans['reason'],'unsupported proposal fail closed')
            c[kind+'_current_witness_abstain']+=1
            assert s.snapshot()==before and stats.snapshot()==base_stats
        req(gate.scope_reads==read_calls and gate.typed_math==math_calls,'unsupported proposal reached native read')
        # Foreign owner, swapped fabricated enrollment and stale source, no mutation.
        foreign=p58.init_bank();p=prior[0]
        assert gate.read(foreign,p)['status']=='REFUSED';c['foreign_owner_refused']+=1
        swapped=dataclasses.replace(p.receipt,role=KINDS[1-KINDS.index(p.receipt.role)],scope='swapped-fabricated',source_id='swap',occurrence_id='swap')
        reg.add(swapped);after=s.snapshot()
        bad=s.packet(swapped)
        assert gate.read(owner,bad)['status']=='REFUSED';c['swapped_role_missing_witness_refused']+=1
        assert s.snapshot()==after and stats.snapshot()==base_stats
        reg.revoke(p.receipt.occurrence_id);after=s.snapshot()
        assert gate.read(owner,p)['status']=='REFUSED';c['stale_foreign_revision_refused']+=1
        fresh=s.packet(p.receipt);req(fresh.source_epoch==reg.epoch and not reg.current(p.receipt),'fresh packet revoked source')
        assert gate.read(owner,fresh)['status']=='REFUSED';c['revoked_current_epoch_refused']+=1
        assert s.snapshot()==after and stats.snapshot()==base_stats
        req(badgate.scope_reads==badgate.typed_math==0,'inverted role reached native typed read')
        c['valid_scope_reads']+=gate.scope_reads;c['detached_native_score_calls']+=gate.typed_math
    # Explicit schema compatibility sanity check: original P69 accepts only actual
    # literal field-tag grammar; archive natural source fails that schema by design.
    from typed import literal_type
    try:literal_type(entries[0].receipt)
    except ValueError:c['p69_archive_schema_refused']+=1
    else:raise AssertionError('unexpected P69 schema match')
    # Arithmetic adapter parity on authentic P69 explicit-field schema. Reuse
    # actual source registration and compare P69 and adapted ledgers on same rows.
    p69=imported(p69_path,'p69_fixture')
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=71)
    items=p69.source_declarations([('gentle nurse','careful doctor'),('careful doctor','gentle nurse')]);reg=Registry();ev=[]
    for group,r in items:
        reg.add(r);ids=tokenizer.ids(r.raw);sites,selected=tokenizer.prove(r,ids)
        req(p69.literal_type(r)==r.role,'P69 explicit role source')
        ev.append((group,EnrolledRole(r,ids,sites,selected,'independent explicit fixture type')))
    s=Session(p58.init_bank(),reg,tokenizer,enc);orig=TypedStats(s);other=ArchiveTypedStats(s,Evidence([e for _,e in ev]))
    for group,e in ev:
        p=s.packet(e.receipt);usage=s.owner.sdr_column_usage.clone();_,entry=s.register(s.owner,(p,))
        sham=KINDS[1-KINDS.index(e.receipt.role)] if group%2 else e.receipt.role
        orig.note(p,entry,usage,deranged_type=sham);other.note(p,entry,usage,deranged_type=sham)
        req(orig.snapshot()==other.snapshot(),'P69 arithmetic adapter mismatch')
        a,b=orig.typed_view(p),other.typed_view(p)
        req(a[0]==b[0] and torch.equal(a[1],b[1]) and torch.equal(a[2],b[2]),'P69 same-schema local usage mismatch')
        c['p69_explicit_schema_ledger_parity']+=1
    for k,v in {'actual_global_usage_accounted':44,'valid_gated_type_views':44,'known_proposal_unregistered_row_refused':44,
                'inverted_role_proposal_refused':44,'same_lexical_different_sites_admitted':4,'cross_old_views':242,'cross_typed_changed':0,
                'unknown_predicate_current_witness_abstain':4,'unseen_equivalent_current_witness_abstain':4,'withheld_verb_current_witness_abstain':4,
                'matched_role_pair_checkpoints':22,'matched_pair_old_views':220,'p69_explicit_schema_ledger_parity':4}.items():
        req(c[k]==v,'changed qualification '+k)
    return dict(scope='P75 source proposal plus independent pre-enrolled fixture role evidence/P58 exact current row, P69-style detached normalization; no authority or default',torch=torch.__version__,known_sources=len(positive),positive_occurrences=len(sequences),unsupported_occurrences=len(neg),counts=dict(c),calibration=calibration,source_manifest=[dict(event=e.receipt.occurrence_id,role=e.receipt.role,raw=e.receipt.raw.decode(),full_ids=e.full_ids,sites=e.sites,ids=e.ids,origin=e.origin) for e in entries],records=records,matched_pair_records=paired)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p58',type=Path);p.add_argument('p69',type=Path);p.add_argument('p75',type=Path);p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.p58,a.p69,a.p75,a.archive,a.assets),indent=2,sort_keys=True)+'\n')
