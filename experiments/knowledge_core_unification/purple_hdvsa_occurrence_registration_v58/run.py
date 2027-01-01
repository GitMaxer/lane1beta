import argparse,collections,dataclasses,gzip,json
from pathlib import Path
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from ziwago.cognition.language.parts.banks import ReadoutBanks
from registration import *
from reader import ReadLease
import pilot_scope,reader,writer,ziwago.cognition.language.parts.banks as bmod,ziwago.cognition.language.parts.readout_math as mmod,ziwago.core.sdr as smod
import pole_witness,ziwago.app.tokenizer as tokmod
PIN='218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a'
def file_sha(p):return hs(Path(p).read_bytes())
def init_bank():
    b=Bank();b.sdr_column_usage.fill_(1.0);b.apical_min_resonance=.25
    return b
def literal(raw,span,nth=0):
    raw=raw.encode();s=span.encode();starts=[];i=0
    while True:
        j=raw.find(s,i)
        if j<0:break
        starts.append(j);i=j+len(s)
    start=starts[nth];return raw,start,start+len(s)
def declare(name,source,span,nth=0,source_name=None):
    raw,start,end=literal(source,span,nth)
    # This is explicit independently declared event scope, not learned event identity.
    return LiteralOccurrence('p58-event:'+name,source_name or name,0,name+':occurrence',raw,start,end,'AGENT','actor-span',span)
def archive_fixture(path):
    req(file_sha(path)==PIN,'archive')
    raw=json.load(gzip.open(path))['results']
    for rec in raw:
        for x in rec['raw_guard']['rows']:
            if x['text']=='The young architect follows the old engineer.':
                return x['text'],tuple(x['ids'])
    raise AssertionError('missing pinned source')
def audited_chronology(preflight,repeat):
    req(file_sha(preflight)=='3db6b903967797729637da6fd476724c792c0723321f16b1b1822e104a122176','G13c preflight')
    req(file_sha(repeat)=='af0bbd588eb196eafc8913931345af5ad5cb1e23274205c4bd99ebdf47bc1b2c','G13c repeated audit')
    a=json.load(open(preflight));b=json.load(open(repeat));sources=a['source_receipts']
    req(len(sources)==48 and all(tuple(e['position'] for e in x['events'])==(0,1) for x in sources),'G13c two observed eligible event positions')
    out={'preflight_sources':len(sources),'distinct_full_bpe_digests':len({x['full_bpe']['ids_sha'] for x in sources}),
         'event_position_records':sum(len(z['events']) for z in sources),'modes':{}}
    for k,v in b['base_repeat_audit'].items():
        req(len(v['rows'])==12 and all(x['count']==2 for x in v['rows']),'G13c equal duplicate count')
        out['modes'][k]={'two_bpe_copies':len(v['rows']),'original_strict':v['strict_routes'],'posthoc_exact':v['repeat_exact_routes']}
    return out

def run(archive,assets,preflight,repeat):
    pins={writer.__file__:'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',pole_witness.__file__:'10479c2876abd2895d9045cdd2506b8ad8bfd416192063b3b67d97d743827f4f',tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
          reader.__file__:'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
          bmod.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',
          mmod.__file__:'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f',
          smod.__file__:'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
          assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
          assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    req(all(file_sha(p)==v for p,v in pins.items()),'pinned source/assets')
    torch.set_num_threads(1)
    _init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
    tokenizer=Tokenizer(*_worker_bpe_state());archive_text,archive_ids=archive_fixture(archive)
    req(tokenizer.ids(archive_text.encode())==archive_ids,'exact actual old archived source BPE')
    c=collections.Counter();details=[]
    for seed in (71,72):
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        # One archived source, three synthetic controlled alias forms,
        # independent event replay and two exact occurrences in one source.
        dual='The young architect follows the young architect.'
        events=[declare('old',archive_text,'young architect'),
                declare('reversed','The architect young follows the old engineer.','architect young'),
                declare('independent-event',archive_text,'young architect',source_name='old'),
                declare('repetition','The young young architect follows the old engineer.','young young architect'),
                declare('dual-first',dual,'young architect',0,source_name='dual'),
                declare('dual-second',dual,'young architect',1,source_name='dual'),
                declare('different',archive_text,'old engineer')]
        registry=Registry()
        for r in events:registry.add(r)
        owner=init_bank();ref=init_bank()
        s=Session(owner,registry,tokenizer,enc)
        packets=[s.packet(r) for r in events]
        assert len({p.witness for p in packets})==7 and packets[0].full_ids==packets[2].full_ids and packets[4].full_ids==packets[5].full_ids
        assert packets[4].selected_ids==packets[5].selected_ids and packets[4].sites!=packets[5].sites
        # Native projected bag anchors coincide for actual order/multiplicity aliases.
        assert all(torch.equal(s.anchor(packets[0]),s.anchor(p)) for p in packets[1:6])
        c['alias_anchor_pairs']+=5
        observed=[]
        for i,p in enumerate(packets):
            before=s.snapshot()
            if i==1:
                try:s.register(owner,(p,),inject_failure=True)
                except ValueError as ex:assert str(ex)=='injected failure after actual native staged writer';c['rollback_after_native_stage']+=1
                else:raise AssertionError('injected failure accepted')
                assert s.snapshot()==before
            if i==0:
                for fake in (dataclasses.replace(p.receipt,scope='invented-foreign-event'),dataclasses.replace(p.receipt,revision=1),dataclasses.replace(p.receipt,occurrence_id='invented-occurrence')):
                    forged=s.packet(fake)
                    try:s.register(owner,(forged,))
                    except ValueError:c['unenrolled_occurrence_refused']+=1
                    else:raise AssertionError('unregistered source receipt accepted')
                    assert s.snapshot()==before
                for bad in [dataclasses.replace(p,full_ids=p.full_ids[::-1]),dataclasses.replace(p,sites=p.sites[::-1]),dataclasses.replace(p,selected_ids=p.selected_ids[::-1]),dataclasses.replace(p,source_epoch=p.source_epoch-1),dataclasses.replace(p,sites=p.sites+(p.sites[-1],),selected_ids=p.selected_ids+(p.selected_ids[-1],))]:
                    try:s.register(owner,(bad,))
                    except ValueError:c['bad_order_source_epoch_refused']+=1
                    else:raise AssertionError('bad packet accepted')
                    assert s.snapshot()==before
                try:s.register(ref,(p,))
                except ValueError:c['foreign_owner_refused']+=1
                else:raise AssertionError('foreign accepted')
                assert s.snapshot()==before
                try:s.register(owner,(p,packets[2]))
                except ValueError:c['conflicting_copy_refused']+=1
                else:raise AssertionError('conflict accepted')
                assert s.snapshot()==before
            # one evidence receipt repeated byte-exact twice, stage once
            status,entry=s.register(owner,(p,p));assert status=='APPEND' and entry.row==i
            c['native_appends']+=1
            if i:
                for old in observed:
                    now=s.scoped_read(owner,old[0]);c['old_read_comparisons']+=1
                    c['old_scoped_row_vector_exact']+=int(now[:2]==old[1][:2])
                    c['old_scoped_score_equal']+=int(now[2]==old[1][2])
                    full=s.scoped_read(owner,old[0],full_sdr=True)
                    c['full_source_old_scoped_row_vector_exact']+=int(full[:2]==old[2][:2])
                    c['full_source_old_scoped_score_equal']+=int(full[2]==old[2][2])
                    c['full_source_old_scoped_score_changed']+=int(full[2]!=old[2][2])
                    # Bare stock is a separate diagnostic: no source authority.
                    with ReadLease(owner,s.scope,s.rows) as lease:
                        bare=lease.cleanup(owner,old[0].receipt.raw.decode(),None,s.anchor(old[0]),
                            ReadoutMath.compute_cortical_sdr2048(list(old[0].selected_ids)))
                        assert not bare.authority and not bare.execution_permitted
                    c['bare_old_row_correct']+=int(bare.telemetry['row']==old[1][0])
                    c['bare_old_row_wrong']+=int(bare.telemetry['row']!=old[1][0])

            after=s.snapshot();read=s.scoped_read(owner,p)
            status,e=s.register(owner,(p,p));assert status=='REPEAT' and e is entry and s.snapshot()==after
            assert s.scoped_read(owner,p)==read
            c['exact_duplicate_no_write_no_score_change']+=1
            observed.append((p,read,s.scoped_read(owner,p,full_sdr=True)))
            idx=ReadoutBanks._imprint_ca3_pole(ref,s.anchor(p),list(p.selected_ids),[],1.)
            details.append({'seed':seed,'case':p.receipt.occurrence_id,'row':entry.row,'unrestricted_stock_row':idx,
                            'full_bpe_sha':digest_json(p.full_ids),'span_sites':p.sites,'selected_bpe':p.selected_ids,
                            'event_witness':p.witness,'anchor_sha':entry.vector_sha,'row_sha':entry.row_sha})
        c['final_scoped_rows']+=len(s.rows);c['final_unrestricted_stock_rows']+=len(ref.w_ca3_attractors)
        # Stale/foreign lookup invalidates outside event lease, no implicit stock fallback.
        before=s.snapshot();old=packets[0]
        with ReadLease(owner,s.scope,s.rows) as lease:
            q=s.anchor(old);d=lease.cleanup(owner,old.receipt.raw.decode(),old.receipt,q,ReadoutMath.compute_cortical_sdr2048(list(old.selected_ids)))
            assert d.receipt is not None
            registry.revoke(old.receipt.occurrence_id)
            row,_,_=lease.resolve(owner,d.vector,d.receipt);assert row is None;c['revoked_native_read_receipt_refused']+=1
        after=s.snapshot();assert after[:-1]==before[:-1]
        for op in (lambda:s.scoped_read(owner,old),lambda:s.register(owner,(old,))):
            try:op()
            except ValueError:c['revoked_or_stale_packet_refused']+=1
            else:raise AssertionError('revoked packet allowed')
            assert s.snapshot()==after
        s.scope.close()
        fresh=s.packet(events[-1])
        try:s.scoped_read(owner,fresh)
        except ValueError:c['closed_lease_refused']+=1
        else:raise AssertionError('closed lease accepted')
    for k,v in {'alias_anchor_pairs':10,'native_appends':14,'old_read_comparisons':42,'old_scoped_row_vector_exact':42,'full_source_old_scoped_row_vector_exact':42,'full_source_old_scoped_score_changed':40,'old_scoped_score_equal':42,'bare_old_row_wrong':30,
                'exact_duplicate_no_write_no_score_change':14,'rollback_after_native_stage':2,'bad_order_source_epoch_refused':10,
                'foreign_owner_refused':2,'conflicting_copy_refused':2,'unenrolled_occurrence_refused':6,'final_scoped_rows':14,
                'revoked_native_read_receipt_refused':2,'revoked_or_stale_packet_refused':4,'closed_lease_refused':2}.items():
        req(c[k]==v,'changed qualification '+k)
    return dict(scope='native source-only readout component + trusted event fixture registration, no physical ticks/W/fact authority',torch=torch.__version__,counts=dict(c),cases=details,g13c_posthoc=audited_chronology(preflight,repeat))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path)
    p.add_argument('preflight',type=Path);p.add_argument('repeat',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.archive,a.assets,a.preflight,a.repeat),indent=2,sort_keys=True)+'\n')
