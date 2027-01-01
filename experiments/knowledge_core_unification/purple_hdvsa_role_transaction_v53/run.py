import argparse,collections,dataclasses,gzip,json,hashlib,time
from pathlib import Path
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cognition.language import role_vsa as native
from transaction import *

PIN='218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a'
ACT=(5679,11864,17555);PASS=(3940,8672,17455)
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parse(ids,f):
    req(ids[0]==383 and ids[-1]==13,'grammar')
    ids=ids[1:-1]
    if ACT[f] in ids:
        i=ids.index(ACT[f]);req(ids[i+1]==262,'active separator')
        a,p=ids[:i],ids[i+2:]
    else:
        i=ids.index(318);req(ids[i:i+4]==[318,PASS[f],416,262],'passive separator')
        p,a=ids[:i],ids[i+4:]
    req(bool(a) and bool(p),'span')
    return {'AGENT':a,'ACTION':[ACT[f]],'RECIPIENT':p,'OBJECT':[13]}
def enc_sig(e):
    return [sha(e.base_active_bins),sha(e.w_proj),sha(e.module_offsets),
            hashlib.sha256(json.dumps(e.bpe_children,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            hashlib.sha256(json.dumps(e.vocab,sort_keys=True,separators=(',',':')).encode()).hexdigest()]
def record_equiv(rec,codes,roles):
    return all(torch.equal(rec.read(rec.owner,rec.epoch,r)[1],native.role_trace(codes,r)) and
        torch.equal(rec.read(rec.owner,rec.epoch,r)[2],native.token_code_to_projector_column(native.role_trace(codes,r),516)) for r in roles)
def run(archive,assets):
    req(file_sha(native.__file__)=='aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed','role source hash')
    import ziwago.core.sdr as mod
    req(file_sha(mod.__file__)=='d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b','encoder hash')
    req(file_sha(archive)==PIN,'archive hash')
    req(file_sha(assets/'vocab.json')=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','vocab hash')
    req(file_sha(assets/'merges.txt')=='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5','merge hash')
    torch.set_num_threads(1)
    encs={s:CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=s) for s in (71,72)}
    initial={s:enc_sig(e) for s,e in encs.items()}
    counter=collections.Counter();details=[]
    for i,x in enumerate(json.load(gzip.open(archive))['results']):
        if x['kind']!='replacement':continue
        row=x['raw_guard']['rows'];ids0,ids1=[z['ids'] for z in row]
        a,b=[parse(z['ids'],x['family']) for z in row]
        if a['RECIPIENT']==b['RECIPIENT']:raise AssertionError('not replacement')
        e=encs[x['seed']];rec=Record(native,e,str(i),ids0,a);pre=rec.snapshot()
        expected={r:encode(e,b[r]) for r in ROLES}
        old_codes=rec.codes()
        old={r:rec.read(rec.owner,0,r) for r in ROLES}
        auth=rec.authorize_fixture('RECIPIENT',ids1,b)
        counter['source_cases']+=1
        for changes in ({'owner':'other'},{'epoch':1},{'role':'AGENT'},{'new_source':'wrong'},{'old_source':'wrong'},{'old_bundle':'wrong'},{'new_frame_sha':'wrong'}):
            try: rec.edit(dataclasses.replace(auth,**changes),ids1,b)
            except ValueError:counter['bad_edit_refused']+=1
            else:raise AssertionError('accepted invalid edit')
            assert rec.snapshot()==pre
        bad=dict(b);bad['AGENT']=[999]
        try:rec.edit(rec.authorize_fixture('RECIPIENT',ids1,bad),ids1,bad)
        except ValueError:counter['multi_facet_refused']+=1
        else:raise AssertionError('accepted multi edit')
        assert rec.snapshot()==pre
        try:rec.edit(auth,ids1,b)
        except ValueError as ex:
            counter['legitimate_change_refused']+=1; details.append({'case':i,'reason':str(ex)});assert rec.snapshot()==pre;continue
        counter['local_full_bundle_exact']+=int(torch.equal(rec.bundle(),native.bundle_roles(expected)))
        for r in ROLES:
            got=rec.read(rec.owner,rec.epoch,r);full=native.role_trace(expected,r);proj=native.token_code_to_projector_column(full,516)
            counter['full_trace_exact']+=int(torch.equal(got[1],full))
            counter['full_projection_exact']+=int(torch.equal(got[2],proj))
            expected_role=native.k_wta_by_block(expected[r]).reshape_as(got[1])
            k='edited' if r=='RECIPIENT' else 'retained'
            counter[k+'_trace_correct']+=int(torch.equal(got[1],expected_role))
            counter['noedit_'+k+'_trace_correct']+=int(torch.equal(old[r][1],expected_role))
            counter[k+'_trace_changed']+=int(not torch.equal(got[1],old[r][1]))
            counter[k+'_projected_changed']+=int(not torch.equal(got[2],old[r][2]))
            counter[k+'_raw_changed']+=int(not torch.equal(got[0],old[r][0]))
            if r!='RECIPIENT':
                counter['adjacent_stored_bytes_exact']+=int(torch.equal(old_codes[r],rec.codes()[r]))
        after=rec.snapshot()
        try:rec.edit(auth,ids1,b)
        except ValueError:counter['replay_refused']+=1
        else:raise AssertionError('replay accepted')
        for owner,epoch in [('foreign',1),(rec.owner,0)]:
            try:rec.read(owner,epoch,'RECIPIENT')
            except ValueError:counter['stale_foreign_read_refused']+=1
            else:raise AssertionError('bad read')
        assert rec.snapshot()==after
        rec.edit(rec.authorize_fixture('RECIPIENT',ids0,a),ids0,a)
        counter['roundtrip_bundle_exact']+=int(rec.snapshot()[4:]==pre[4:])
        counter['roundtrip_reads_exact']+=sum(all(torch.equal(t,u) for t,u in zip(old[r],rec.read(rec.owner,2,r))) for r in ROLES)
    # Construct ordering collision of actual multi-BPE union [a,b] and [b,a].
    # New span is distinct but exactly same code, must refuse even with trusted receipt.
    for seed,e in encs.items():
        a={'AGENT':[6253],'ACTION':[5679],'RECIPIENT':[1097,26419],'OBJECT':[13]}
        b=dict(a,RECIPIENT=[26419,1097]); rec=Record(native,e,str(seed),[1,2],a)
        pre=rec.snapshot();assert torch.equal(encode(e,a['RECIPIENT']),encode(e,b['RECIPIENT']))
        try:rec.edit(rec.authorize_fixture('RECIPIENT',[2,1],b),[2,1],b)
        except ValueError:counter['distinct_order_alias_refused']+=1
        else:raise AssertionError('alias accepted')
        assert rec.snapshot()==pre
        b=dict(a,RECIPIENT=a['AGENT']) # same span is legal intentional repeat
        rec.edit(rec.authorize_fixture('RECIPIENT',[3],b),[3],b)
        counter['same_span_repeat_admitted']+=1
        assert torch.equal(rec.read(rec.owner,1,'RECIPIENT')[1],native.role_trace(rec.codes(),'RECIPIENT'))
        # Distinct ordering collides across roles, not just old/new within one slot.
        a={'AGENT':[1097,26419],'ACTION':[5679],'RECIPIENT':[6253],'OBJECT':[13]}
        b=dict(a,RECIPIENT=[26419,1097]);rec=Record(native,e,str(seed),[4],a);pre=rec.snapshot()
        try:rec.edit(rec.authorize_fixture('RECIPIENT',[5],b),[5],b)
        except ValueError as ex:
            assert str(ex)=='cross-slot source collision';counter['cross_slot_collision_refused']+=1
        else:raise AssertionError('cross-slot alias accepted')
        assert rec.snapshot()==pre

    counter['encoder_static_tables_exact']=sum(enc_sig(e)==initial[s] for s,e in encs.items())
    req(counter['encoder_static_tables_exact']==2,'encoder state drift')
    # Fixed receipt qualification, deliberately fail closed on changed measured contract.
    for k,v in {'source_cases':60,'local_full_bundle_exact':60,'full_trace_exact':240,
                'full_projection_exact':240,'edited_trace_correct':60,'retained_trace_correct':180,
                'retained_trace_changed':0,'retained_projected_changed':0,'retained_raw_changed':180,
                'roundtrip_bundle_exact':60,'roundtrip_reads_exact':240,'bad_edit_refused':420,
                'multi_facet_refused':60,'replay_refused':60,'stale_foreign_read_refused':120,
                'distinct_order_alias_refused':2,'cross_slot_collision_refused':2}.items():
        req(counter[k]==v,'qualification mismatch: '+k)
    return dict(scope='actual encoder and role_vsa native component read, not whole runtime or real source authority',torch=torch.__version__,counts=dict(counter),refused=details)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.archive,a.assets),indent=2,sort_keys=True)+'\n')
