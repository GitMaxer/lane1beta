"""Cross-component qualification on archived role-replacement input receipts."""
import argparse,collections,dataclasses,gzip,hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
SIBLING=HERE.parent
P58=Path(os.environ.get("P58_DIR",str(SIBLING/"purple_hdvsa_occurrence_registration_v58")))
P63=Path(os.environ.get("P63_DIR",str(SIBLING/"purple_packed_role_lifecycle_v63")))
P64=Path(os.environ.get("P64_DIR",str(SIBLING/"purple_hdvsa_pending_usage_v64")))
for p in (P58,P63,P64):sys.path.insert(0,str(p))

from registration import Session,Tokenizer,Packet,FIELDS,row_sha,tsha,req
from pilot_scope import LiteralOccurrence,Registry,PilotScope
from writer import Bank
import pilot_scope,writer,reader,pole_witness
from lifecycle import RoleFrame,ROLES,native_encode,digest
from bridge import Bridge
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state,_GPT2_BYTE_DECODER
import ziwago.app.tokenizer as tokmod
import ziwago.cognition.language.parts.banks as bmod
import ziwago.cognition.language.parts.readout_math as mmod
import ziwago.core.sdr as smod
import ziwago.cognition.language.role_vsa as rolemod
import registration,pending,lifecycle

# Import P63 run under a unique name, no shadowing of this runner.
spec=importlib.util.spec_from_file_location('p63_reference',P63/'run.py')
p63=importlib.util.module_from_spec(spec);spec.loader.exec_module(p63)

PINS={'archive':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a',
      'P58_registration':'8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41',
      'P64_pending':'95d30efd1dda1a683ca0b8ce9907a825fac1ba6db904ea590684f33eeea6ecf0',
      'P63_lifecycle':'1dc0e4fdc8ebc350e79d322dfd5c264da67417e82c38259c74beec22a5a4b575',
      'P63_run':'3df0a1f47103f43bae9872c07b3766915bb7835ade47b5798be2cfc387864b97',
      'native_pilot_scope':'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
      'native_writer':'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',
      'native_reader':'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
      'native_witness':'10479c2876abd2895d9045cdd2506b8ad8bfd416192063b3b67d97d743827f4f',
      'native_tokenizer':'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
      'native_banks':'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',
      'native_math':'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f',
      'native_encoder':'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
      'native_role':'aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed',
      'vocab':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
      'merges':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verified_load(archive,assets):
    paths={'archive':archive,'P58_registration':registration.__file__,'P64_pending':pending.__file__,'P63_lifecycle':lifecycle.__file__,'P63_run':P63/'run.py',
           'native_pilot_scope':pilot_scope.__file__,'native_writer':writer.__file__,'native_reader':reader.__file__,'native_witness':pole_witness.__file__,
           'native_tokenizer':tokmod.__file__,'native_banks':bmod.__file__,'native_math':mmod.__file__,'native_encoder':smod.__file__,'native_role':rolemod.__file__,
           'vocab':assets/'vocab.json','merges':assets/'merges.txt'}
    req(all(file_sha(p)==PINS[k]for k,p in paths.items()),'pinned component/native sources and BPE assets')
    _init_bpe_worker(str(paths['vocab']),str(paths['merges']))
    tokenizer=Tokenizer(*_worker_bpe_state())
    enc,kernel,cases=p63.load(archive,assets)
    records=json.load(gzip.open(archive))['results']
    return enc,kernel,tokenizer,cases,records

def exact_recipient(tokenizer,source,full,frame,family,name,version):
    """Fixed grammar identifies concrete recipient token sites (not string search)."""
    full=list(full);body=full[1:-1]
    if p63.ACT[family] in body:
        i=body.index(p63.ACT[family])
        req(body[i+1]==262,'active separator')
        sites=tuple(range(i+3,len(full)-1))
    else:
        i=body.index(318);req(body[i:i+4]==[318,p63.PASS[family],416,262],'passive separator')
        sites=tuple(range(1,i+1))
    req(sites and tuple(full[j]for j in sites)==tuple(frame['RECIPIENT']),'exact recipient token indices')
    chunks=[bytes(_GPT2_BYTE_DECODER[c]for c in tokenizer.reverse[t])for t in full]
    raw=source.encode('utf-8');allbytes=b''.join(chunks)
    req(allbytes==b' '+raw and tokenizer.ids(raw)==tuple(full),'exact original BPE/source bytes')
    left=sum(map(len,chunks[:sites[0]]));right=sum(map(len,chunks[:sites[-1]+1]))
    while allbytes[left:left+1]in (b' ',b'\t',b'\r',b'\n'):left+=1
    while allbytes[right-1:right]in (b' ',b'\t',b'\r',b'\n'):right-=1
    req(1<=left<right,'literal raw span')
    occurrence=LiteralOccurrence('p74-event:'+name,'p74-source:'+name,version,'p74-occ:'+name,raw,left-1,right-1,'RECIPIENT','p74-recipient-span',allbytes[left:right].decode('utf-8','strict'))
    got_sites,got_ids=tokenizer.prove(occurrence,tuple(full))
    req(got_sites==sites and got_ids==tuple(frame['RECIPIENT']),'actual Tokenizer.prove recipient span join')
    return occurrence

def declarations(tokenizer,case,records):
    name,seed,source0,source1,f0,f1=case
    r=records[int(name)];raw0,raw1=r['raw_guard']['rows']
    req(source0==raw0['ids'] and source1==raw1['ids'],'exact archived source IDs')
    d0=exact_recipient(tokenizer,raw0['text'],source0,f0,r['family'],name+':old',0)
    d1=exact_recipient(tokenizer,raw1['text'],source1,f1,r['family'],name+':new',1)
    return d0,d1

def fixture(encoder,kernel,tokenizer,case,decls,mode):
    name,seed,source0,source1,f0,f1=case
    registry=Registry();registry.add(decls[0]);registry.add(decls[1])
    owner=Bank();owner.sdr_column_usage.fill_(1.0);owner.apical_min_resonance=.25
    s=Session(owner,registry,tokenizer,encoder)
    p0,p1=[s.packet(d)for d in decls]
    req(p0.full_ids==tuple(source0) and p1.full_ids==tuple(source1),'source evidence packet')
    status,e=s.register(owner,(p0,));req(status=='APPEND' and e.row==0,'old source register')
    frame=RoleFrame(encoder,kernel,mode,'p74:'+name,source0,f0)
    return owner,registry,s,p0,p1,frame

def core_only(bridge):
    snap,frame,w=bridge.payload()
    return snap[:-1],frame,w

def expect_refusal(f,bridge,*,unchanged=True):
    before=bridge.payload()
    try:f()
    except ValueError as ex:
        if unchanged:req(bridge.payload()==before,'refusal mutated paired payload')
        return str(ex)
    raise AssertionError('unsafe paired action admitted')

def read_roles(bridge,owner,packet):
    return {r:p63.read_bytes(bridge.frame_read(owner,bridge.generation,packet,r))for r in ROLES}

def direct_read_roles(frame):
    return {r:p63.read_bytes(frame.read(frame.owner,frame.epoch,r))for r in ROLES}

def exact_anchor(encoder,packet):
    # Independent P63 binary slot -> native physical 64D projected source.
    code=torch.from_numpy(native_encode(encoder,packet.selected_ids).astype(np.float32))
    return torch.nn.functional.normalize(encoder.w_proj@code,dim=0)

def main_case(encoder,kernel,tokenizer,case,decls):
    name,seed,oldsource,newsource,f0,f1=case
    owner,reg,s,p0,p1,packed=fixture(encoder,kernel,tokenizer,case,decls,'packed')
    stock,_,ref,q0,q1,dense=fixture(encoder,kernel,tokenizer,case,decls,'full')
    bridge=Bridge(s,packed,p0,p1,f1,'RECIPIENT')
    permit=bridge.permit_fixture();before=bridge.payload();original_lineage=s.scope._lease
    oldrow=row_sha(owner,0);oldscore=bridge.bank_read(owner,p0,full_sdr=True)['observed']
    b0,rr0=p63.actual_reference(encoder,f0);b1,rr1=p63.actual_reference(encoder,f1)
    got0=read_roles(bridge,owner,p0)
    req(got0==direct_read_roles(dense)==rr0 and p63.tensor_bytes(packed.bundle())==b0,'initial dense/native parity')
    req(owner.digest()==stock.digest() and torch.equal(owner.w_ca3_attractors[0],exact_anchor(encoder,p0)),'initial source physical anchor')
    token=bridge.begin(owner,permit,p1,f1)
    req(bridge.payload()==before and bridge.bank_read(owner,p0,full_sdr=True)['observed']==oldscore,'pending old exact')
    expect_refusal(lambda:bridge.bank_read(owner,p1),bridge)
    req(read_roles(bridge,owner,p0)==got0,'pending frame changed')
    req(s.scope._lease is original_lineage,'pending replaced native lease')
    rt,entry,changed=bridge.commit(owner,permit,token,authorize_fixture=True)
    req(s.scope._lease is original_lineage and s.scope._owner() is owner,'same PilotScope lineage committed')
    req(len(s.rows)==2 and entry.row==1 and row_sha(owner,0)==oldrow and entry.vector_sha==tsha(exact_anchor(encoder,p1)),'committed anchor/old row')
    status,re=ref.register(stock,(q1,));req(status=='APPEND' and re.row==entry.row,'immediate native registration')
    dense.edit(dense.edit_ticket_fixture('RECIPIENT',q1.full_ids,f1),q1.full_ids,f1)
    req(stock.digest()==owner.digest(),'pending commit equals stock immediate Bank')
    got1=read_roles(bridge,owner,p1)
    req(got1==direct_read_roles(dense)==rr1 and p63.tensor_bytes(bridge._frame.bundle())==b1,'packed edit equals native dense')
    newread=bridge.bank_read(owner,p1,full_sdr=True);oldnow=bridge.bank_read(owner,p0,full_sdr=True)
    req(newread['execution_permitted'] is oldnow['execution_permitted'] is False,'no execution grant')
    req(newread['observed']==ref.scoped_read(stock,q1,full_sdr=True) and oldnow['observed']==ref.scoped_read(stock,q0,full_sdr=True),'exact pending read vs dense stock')
    req(oldnow['observed'][:2]==oldscore[:2],'old selected physical anchor drift')
    # Note: same physical anchor and scope do not imply score invariance after lawful usage commit.
    changed_score=oldnow['observed'][2]!=oldscore[2]
    delta=owner.sdr_column_usage-bridge._restore[1].bank.sdr_column_usage
    mass=float(delta.sum())
    # P64 disjoint-support interpretation: actual row and substantive old full query.
    from ziwago.cognition.language.parts.readout_math import ReadoutMath
    query=ReadoutMath.compute_cortical_sdr2048(list(p0.full_ids))
    overlap_row=int(((delta>0)&(owner.w_ca3_sdr[0]>0)).sum())
    overlap_query=int(((delta>0)&(query>1e-6)).sum())
    req(bridge.generation==1,'commit generation')
    expect_refusal(lambda:bridge.frame_read(owner,0,p0,'RECIPIENT'),bridge)
    expect_refusal(lambda:bridge.commit(owner,permit,token,authorize_fixture=True),bridge)
    bridge.restore(owner,rt,authorize_fixture=True)
    req(bridge.payload()==before and bridge.generation==2 and s.scope._lease is original_lineage,'paired exact restored payload/current lease')
    req(read_roles(bridge,owner,p0)==got0 and bridge.bank_read(owner,p0,full_sdr=True)['observed']==oldscore,'restored all native reads')
    expect_refusal(lambda:bridge.bank_read(owner,p1),bridge)
    expect_refusal(lambda:bridge.frame_read(owner,0,p0,'RECIPIENT'),bridge)
    expect_refusal(lambda:bridge.restore(owner,rt,authorize_fixture=True),bridge)
    expect_refusal(lambda:bridge.begin(owner,permit,p1,f1),bridge)
    # Clean role frame vs raw unbound preserve distinction as in P63.
    unchanged=[r for r in ROLES if r!='RECIPIENT']
    trace_column_kept=sum(got1[r][3:]==got0[r][3:]for r in unchanged)
    raw_changed=sum(got1[r][0]!=got0[r][0]for r in unchanged)
    s.scope.close();ref.scope.close()
    return {'case':name,'seed':seed,'old_scope':p0.receipt.scope,'new_scope':p1.receipt.scope,'old_event_witness':p0.witness,'new_event_witness':p1.witness,
            'old_selected_ids':list(p0.selected_ids),'new_selected_ids':list(p1.selected_ids),'old_sites':p0.sites,'new_sites':p1.sites,'old_revision':p0.receipt.revision,'new_revision':p1.receipt.revision,
            'old_row_sha':oldrow,'new_anchor_sha':entry.vector_sha,'old_full_score_before':oldscore[2],'old_full_score_after':oldnow['observed'][2],
            'old_score_changed_after_lawful_append':changed_score,'usage_delta_sum':mass,'usage_overlap_old_row':overlap_row,'usage_overlap_substantive_old_full_query':overlap_query,'packed_changed_coordinates':changed,
            'initial_role_reads_exact':4,'pending_role_reads_exact':4,'committed_role_reads_exact':4,'restored_role_reads_exact':4,
            'untouched_clean_trace_column_exact':trace_column_kept,'untouched_raw_unbound_changed':raw_changed,
            'same_native_scope_lineage':True,'exact_stock_bank_and_reads':True,'exact_paired_payload_restore':True,
            'committed_row_count':2,'restored_row_count':1,'restore_generation':2,'execution_permitted':False}

def negative_cases(encoder,kernel,tokenizer,case,decls):
    name,_,src0,src1,f0,f1=case
    c=collections.Counter()
    def fresh():
        owner,reg,s,p0,p1,frame=fixture(encoder,kernel,tokenizer,case,decls,'packed')
        b=Bridge(s,frame,p0,p1,f1,'RECIPIENT')
        return owner,reg,s,p0,p1,b,b.permit_fixture()
    owner,reg,s,p0,p1,b,permit=fresh()
    wrong=Bank()
    for key,call in [('foreign_owner',lambda:b.begin(wrong,permit,p1,f1)),
                     ('copied_permit',lambda:b.begin(owner,dataclasses.replace(permit),p1,f1)),
                     ('copied_packet',lambda:b.begin(owner,permit,dataclasses.replace(p1),f1)),
                     ('wrong_role_span',lambda:b.begin(owner,permit,p1,{**f1,'RECIPIENT':f0['RECIPIENT']})),
                     ('overlap_two_roles',lambda:b.begin(owner,permit,p1,{**f1,'AGENT':[1]})),
                     ('injected_after_bank_stage',lambda:b.begin(owner,permit,p1,f1,inject='after_bank_stage'))]:
        expect_refusal(call,b);c[key]+=1
    token=b.begin(owner,permit,p1,f1)
    expect_refusal(lambda:b.begin(owner,permit,p1,f1),b);c['duplicate_pending']+=1
    expect_refusal(lambda:b.commit(owner,permit,dataclasses.replace(token),authorize_fixture=True),b);c['copied_pending']+=1
    expect_refusal(lambda:b.commit(owner,permit,token),b);c['missing_explicit_commit']+=1
    old_scope=s.scope;other_scope=PilotScope(owner,reg);s.scope=other_scope
    expect_refusal(lambda:b.commit(owner,permit,token,authorize_fixture=True),b);c['foreign_scope_lineage']+=1
    s.scope=old_scope;other_scope.close()
    # A token from a genuinely distinct bridge is not a valid token here.
    o2,r2,s2,x2,y2,b2,p2=fresh()
    t2=b2.begin(o2,p2,y2,f1)
    expect_refusal(lambda:b.commit(owner,permit,t2,authorize_fixture=True),b);c['foreign_pending_token']+=1
    b2.cancel(o2,p2,t2);s2.scope.close()
    b.cancel(owner,permit,token)
    expect_refusal(lambda:b.commit(owner,permit,token,authorize_fixture=True),b);c['cancelled_commit']+=1
    s.scope.close()
    # Corrupted private sidecar/role staging, not actual Bank/frame.
    for corrupt in ('usage','role'):
        owner,reg,s,p0,p1,b,permit=fresh();token=b.begin(owner,permit,p1,f1)
        if corrupt=='usage':b._pending[1].delta[0]+=1.
        else:b._pending[2]._state=dataclasses.replace(b._pending[2]._state,source=(1,))
        expect_refusal(lambda:b.commit(owner,permit,token,authorize_fixture=True),b);c['corrupt_'+corrupt]+=1
        b.discard_stale(owner,token);s.scope.close()
    # Partial commit failures across both exact component boundaries.
    for point in ('after_bank_fields','after_bank_commit','after_role_commit'):
        owner,reg,s,p0,p1,b,permit=fresh();before=b.payload();token=b.begin(owner,permit,p1,f1)
        msg=expect_refusal(lambda:b.commit(owner,permit,token,authorize_fixture=True,inject=point),b)
        req('injected' in msg and b.payload()==before and len(s.rows)==1 and b.generation==0,'paired fault rollback')
        expect_refusal(lambda:b.bank_read(owner,p1),b)
        expect_refusal(lambda:b.commit(owner,permit,token,authorize_fixture=True),b)
        req(read_roles(b,owner,p0)==p63.actual_reference(encoder,f0)[1],'rollback read parity')
        c['rollback_'+point]+=1;s.scope.close()
    owner,reg,s,p0,p1,b,permit=fresh();before=b.payload();token=b.begin(owner,permit,p1,f1)
    rt,_,_=b.commit(owner,permit,token,authorize_fixture=True);after=b.payload()
    expect_refusal(lambda:b.restore(owner,rt),b);c['missing_explicit_restore']+=1
    expect_refusal(lambda:b.restore(owner,dataclasses.replace(rt),authorize_fixture=True),b);c['copied_restore_token']+=1
    expect_refusal(lambda:b.restore(owner,rt,authorize_fixture=True,inject='after_restore_bank'),b);c['partial_restore_rollback']+=1
    req(b.payload()==after and read_roles(b,owner,p1)==p63.actual_reference(encoder,f1)[1],'partial restore rollback retains committed frame')
    b.restore(owner,rt,authorize_fixture=True);req(b.payload()==before,'second explicit restore after partial failure')
    s.scope.close()
    for which in ('old','new','external_epoch'):
        owner,reg,s,p0,p1,b,permit=fresh();token=b.begin(owner,permit,p1,f1);payload=core_only(b)
        if which=='external_epoch':
            # independently enrolled unrelated event changes epoch; not reversible by bridge.
            reg.add(dataclasses.replace(p1.receipt,scope='other-event',source_id='other-source',occurrence_id='other-occ'))
        else:reg.revoke((p0 if which=='old'else p1).receipt.occurrence_id)
        epoch=reg.epoch
        expect_refusal(lambda:b.commit(owner,permit,token,authorize_fixture=True),b)
        req(core_only(b)==payload and reg.epoch==epoch,'external epoch rollback or physical side effect')
        b.discard_stale(owner,token);c['stale_or_revoked_'+which]+=1
        s.scope.close()
    # Revocation after commit blocks restore; registry is never rolled backward.
    for which in ('old','new'):
        owner,reg,s,p0,p1,b,permit=fresh();token=b.begin(owner,permit,p1,f1)
        rt,_,_=b.commit(owner,permit,token,authorize_fixture=True);payload=core_only(b)
        reg.revoke((p0 if which=='old'else p1).receipt.occurrence_id);epoch=reg.epoch
        expect_refusal(lambda:b.restore(owner,rt,authorize_fixture=True),b)
        req(core_only(b)==payload and reg.epoch==epoch,'restore swallowed revocation')
        c['revoked_restore_'+which]+=1;s.scope.close()
    # Same scope, independent source ID: both receipts current but P58 intentionally
    # owns at most one bank event per scope; bridge must not invent MERGE.
    oldd,newd=decls
    same=dataclasses.replace(newd,scope=oldd.scope,source_id='independent-alias-source',occurrence_id='same-scope-distinct')
    owner,reg,s,p0,p1,frame=fixture(encoder,kernel,tokenizer,case,(oldd,same),'packed')
    req(reg.current(p0.receipt) and reg.current(p1.receipt),'same-scope current fixture')
    old=s.snapshot();fb=frame.snapshot()
    try:Bridge(s,frame,p0,p1,f1,'RECIPIENT')
    except ValueError as ex:req('independent enrolled event' in str(ex),'same-scope refusal reason')
    else:raise AssertionError('same current scope admitted')
    req(s.snapshot()==old and frame.snapshot()==fb,'same-scope refusal mutated')
    c['current_same_scope_distinct_source_refused']+=1;s.scope.close()
    # Source same-scope revision: existing P58 Session intentionally does not rewrite a registered scope.
    owner,reg,s,p0,p1,b,permit=fresh()
    foreign=dataclasses.replace(p1.receipt,scope=p0.receipt.scope,source_id=p0.receipt.source_id,revision=p0.receipt.revision+1,occurrence_id='new-revision-same-source')
    reg.add(foreign);old=core_only(b)
    req(not reg.current(p0.receipt),'old revision should be stale')
    expect_refusal(lambda:b.begin(owner,permit,s.packet(foreign),f1),b)
    req(core_only(b)==old,'same-source revision edited prior event/role')
    c['same_scope_revision_refused']+=1;s.scope.close()
    # Scope closed is not revivable by a fixture grant.
    owner,reg,s,p0,p1,b,permit=fresh();s.scope.close()
    expect_refusal(lambda:b.begin(owner,permit,p1,f1),b);c['closed_scope_refused']+=1
    return dict(c)

def run(archive,assets):
    torch.set_num_threads(1)
    enc,kernel,tokenizer,cases,records=verified_load(archive,assets)
    out=[];neg={}
    first={}
    for case in cases:
        decls=declarations(tokenizer,case,records)
        out.append(main_case(enc[case[1]],kernel,tokenizer,case,decls))
        if case[1]not in first:first[case[1]]=case,decls
    for seed,(case,decls)in first.items():neg[str(seed)]=negative_cases(enc[seed],kernel,tokenizer,case,decls)
    return {"scope":"actual disposable component only: independently enrolled distinct occurrence append plus exact observed role-span edit, no execution/fact/Flat admission",
            "source_pins":PINS,"cases":out,"negative_cases":neg,"release_permitted":False,
            "actual_component_cases":len(out),"new_physical_ticks":0,
            "summary":{"paired_appends_and_edits":len(out),"exact_paired_stock_bank_and_reads":sum(r['exact_stock_bank_and_reads']for r in out),
                       "exact_paired_restores":sum(r['exact_paired_payload_restore']for r in out),
                       "same_scope_lineages":sum(r['same_native_scope_lineage']for r in out),
                       "old_full_scores_changed_after_commit":sum(r['old_score_changed_after_lawful_append']for r in out),
                       "usage_overlap_old_rows":sum(r["usage_overlap_old_row"]for r in out),
                       "usage_overlap_substantive_old_full_query":sum(r["usage_overlap_substantive_old_full_query"]for r in out),
                       "total_role_read_tuples":sum(sum(r[k]for k in ('initial_role_reads_exact','pending_role_reads_exact','committed_role_reads_exact','restored_role_reads_exact'))for r in out),
                       "untouched_clean_trace_column_exact":sum(r['untouched_clean_trace_column_exact']for r in out),
                       "untouched_raw_unbound_changed":sum(r['untouched_raw_unbound_changed']for r in out),
                       "negative_checks":sum(sum(x.values())for x in neg.values())}}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    res=run(a.archive,a.assets);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(res["summary"],sort_keys=True),flush=True)
