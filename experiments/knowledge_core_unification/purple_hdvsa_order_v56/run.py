import argparse,collections,dataclasses,gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cognition.language import role_vsa as native
from order import *
PIN='218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a'
ACT=(5679,11864,17555);PASS=(3940,8672,17455)
ROLES=('AGENT','ACTION','RECIPIENT','OBJECT')
def fh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parse(ids,f):
    req(ids[0]==383 and ids[-1]==13,'grammar')
    p0=ids[1:-1]
    if ACT[f] in p0:
        i=p0.index(ACT[f]);req(p0[i+1]==262,'active separator')
        a,p=p0[:i],p0[i+2:];starts={'AGENT':1,'ACTION':i+1,'RECIPIENT':i+3,'OBJECT':len(ids)-1}
    else:
        i=p0.index(318);req(p0[i:i+4]==[318,PASS[f],416,262],'passive separator')
        p,a=p0[:i],p0[i+4:];starts={'RECIPIENT':1,'ACTION':i+2,'AGENT':i+5,'OBJECT':len(ids)-1}
    return {'AGENT':a,'ACTION':[ACT[f]],'RECIPIENT':p,'OBJECT':[13]},starts
def enc_sig(e):
    return [vector_sha(e.base_active_bins),vector_sha(e.w_proj),vector_sha(e.module_offsets),
            hashlib.sha256(json.dumps(e.bpe_children,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            hashlib.sha256(json.dumps(e.vocab,sort_keys=True,separators=(',',':')).encode()).hexdigest()]
def tensors(enc,frame,starts,mode):
    return {r:encode(enc,frame[r],mode,starts[r]) for r in ROLES}
def actual_trace(codes,r):return native.role_trace(codes,r)
def compare_order(enc,spans,counters,prefix):
    a,b=spans
    req(a!=b,'distinct')
    for mode in ('union','relative','absolute'):
        x,y=encode(enc,a,mode,1),encode(enc,b,mode,1)
        counters[prefix+'_'+mode+'_distinct']+=int(not torch.equal(x,y))
    counters[prefix+'_ordered_witness_distinct']+=int(sig(a)!=sig(b))
    counters[prefix+'_multiset_witness_distinct']+=int(sig(a,False)!=sig(b,False))
    counters[prefix+'_cases']+=1
def run(archive,assets):
    req(fh(archive)==PIN,'archive')
    import ziwago.core.sdr as mod
    req(fh(mod.__file__)=='d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b','encoder')
    req(fh(native.__file__)=='aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed','role')
    req(fh(assets/'vocab.json')=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','vocab')
    req(fh(assets/'merges.txt')=='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5','merges')
    torch.set_num_threads(1)
    encs={s:CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=s) for s in (71,72)}
    initial={s:enc_sig(e) for s,e in encs.items()}
    counters=collections.Counter();spans={s:set() for s in encs}
    # Approved supplied grammar only. Excludes unknown syntax and negative/mismatched
    # clauses from any notion of equivalence or source authorization.
    for x in json.load(gzip.open(archive))['results']:
        kind=x['kind']
        if kind not in ('exact','equivalent','replacement','role_swap_active','role_swap_passive'):continue
        row=x['raw_guard']['rows'];a,b=[parse(z['ids'],x['family']) for z in row]
        f0,s0=a;f1,s1=b;e=encs[x['seed']]
        counters[kind+'_cases']+=1
        for f in (f0,f1):spans[x['seed']].update(tuple(f[r]) for r in ROLES)
        stock0=tensors(e,f0,s0,'union');stock1=tensors(e,f1,s1,'union')
        for mode in ('union','relative','absolute'):
            c0=tensors(e,f0,s0,mode);c1=tensors(e,f1,s1,mode)
            counters[kind+'_'+mode+'_bundle_equal']+=int(torch.equal(native.bundle_roles(c0),native.bundle_roles(c1)))
            for r in ROLES:
                unchanged=f0[r]==f1[r]
                tag=kind+'_'+mode+('_unchanged' if unchanged else '_changed')
                z0,z1=actual_trace(c0,r),actual_trace(c1,r)
                counters[tag+'_role_count']+=1
                counters[tag+'_trace_equal']+=int(torch.equal(z0,z1))
                p0,p1=[native.token_code_to_projector_column(z,516) for z in (z0,z1)]
                counters[tag+'_column_equal']+=int(torch.equal(p0,p1))
                counters[tag+'_source_code_equal']+=int(torch.equal(c0[r],c1[r]))
                if mode!='union':
                    counters[kind+'_'+mode+'_trace_diff_vs_union']+=int(not torch.equal(z0,actual_trace(stock0,r)))+int(not torch.equal(z1,actual_trace(stock1,r)))
        for r in ROLES:
            same=f0[r]==f1[r];counters[kind+'_ordered_expected_match']+=int((sig(f0[r])==sig(f1[r]))==same)
    # Independent adversarial pairs derived from per-seed source inventory.
    import itertools
    for seed,e in encs.items():
        # all observed multi-token actual native source spans, reverse a non-palindrome
        for s in sorted(spans[seed]):
            if len(s)>1 and s!=s[::-1]:compare_order(e,(s,s[::-1]),counters,'observed_reverse')
        ids=sorted({v for s in spans[seed] for v in s})
        for a,b in itertools.combinations(ids[:16],2):
            for x,y in [((a,b),(b,a)),((a,a,b),(a,b,a)),((a,b,a),(b,a,a))]:
                compare_order(e,(x,y),counters,'permutation')
            for x,y in [((a,),(a,a)),((a,b),(a,a,b)),((a,b),(a,b,b))]:
                compare_order(e,(x,y),counters,'repetition')
        # Separate source witness: identical normal anchor, distinct order at registration;
        # exact repeat (same source role/span) does not rewrite anchor.
        reg=WitnessRegistry(str(seed),e)
        span=(1097,26419);rev=span[::-1]
        source=(383,*span,5679,13);other=(383,*rev,5679,13)
        g=reg.fixture_grant('AGENT',source,span)
        assert reg.register(g,'AGENT',source,span)=='new'
        pre=reg.snapshot()
        for bad in (g,dataclasses.replace(reg.fixture_grant('AGENT',other,rev),owner='foreign'),dataclasses.replace(reg.fixture_grant('AGENT',other,rev),role='OBJECT'),dataclasses.replace(reg.fixture_grant('AGENT',other,rev),source='wrong'),dataclasses.replace(reg.fixture_grant('AGENT',other,rev),ordered_span='wrong')):
            try:reg.register(bad,'AGENT',other,rev)
            except ValueError:counters['registration_bad_grant_refused']+=1
            else:raise AssertionError('bad witness')
            assert reg.snapshot()==pre
        try:reg.register(reg.fixture_grant('AGENT',source,rev),'AGENT',source,rev)
        except ValueError as ex:
            assert str(ex)=='span absent from raw source';counters['absent_raw_span_refused']+=1
        else:raise AssertionError('unsupported span')
        assert reg.snapshot()==pre
        for bad_span in ((),(50000,)*33,(True,),(encs[seed].vocab_size,)):
            try:encode(e,bad_span)
            except ValueError:counters['invalid_span_refused']+=1
            else:raise AssertionError('bad ids')
        assert reg.register(reg.fixture_grant('AGENT',other,rev),'AGENT',other,rev)=='distinct_alias'
        counters['separate_identity_same_anchor']+=1
        old=reg.snapshot()
        assert reg.register(reg.fixture_grant('AGENT',other,rev),'AGENT',other,rev)=='repeat'
        assert reg.snapshot()[1]==old[1]
        counters['exact_repeat_anchor_preserved']+=1
        assert len(reg.snapshot()[1])==2 and len({t[1] for t in reg.snapshot()[1]})==1
    counters['encoder_static_tables_exact']=sum(enc_sig(e)==initial[s] for s,e in encs.items())
    req(counters['encoder_static_tables_exact']==2,'encoder mutated')
    for k,v in {'absent_raw_span_refused':2,'invalid_span_refused':8,'registration_bad_grant_refused':10,
                'separate_identity_same_anchor':2,'exact_repeat_anchor_preserved':2,
                'permutation_cases':720,'permutation_relative_distinct':720,'permutation_union_distinct':0,
                'repetition_cases':720,'repetition_relative_distinct':720,'repetition_union_distinct':0,
                'observed_reverse_cases':12,'observed_reverse_relative_distinct':12,
                'equivalent_relative_bundle_equal':60,'equivalent_absolute_bundle_equal':0,
                'equivalent_relative_unchanged_trace_equal':240,'equivalent_union_unchanged_trace_equal':240,
                'equivalent_absolute_unchanged_trace_equal':0}.items():
        req(counters[k]==v,'changed qualification '+k)
    return dict(scope='actual encoder and role_vsa component source-only experiments; no actual native registration, owner training or physiological ticks',torch=torch.__version__,counts=dict(counters),budgets={'native_binary_sdr_packed_bytes':256,'ordered_or_absolute_packed_bytes':256,'witness_and_multiset_digest_bytes_each':32,'dense_FP32_per_sdr_bytes':8192})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.archive,a.assets),indent=2,sort_keys=True)+'\n')
