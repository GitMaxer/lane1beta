"""Actual P58/P64/P63 version boundary qualification on P74 frozen input pairs."""
import argparse,collections,dataclasses,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
P74=Path(os.environ.get("P74_DIR",str(HERE.parent/"purple_source_role_bridge_v74")))
sys.path.insert(0,str(P74))
spec=importlib.util.spec_from_file_location('p74_fixture',P74/'run.py')
p74=importlib.util.module_from_spec(spec);spec.loader.exec_module(p74)
from registration import Session,Packet,FIELDS,row_sha,tsha,req
from pilot_scope import Registry
from pending import Registrar
from writer import Bank
from reader import ReadLease
from lifecycle import RoleFrame,ROLES
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from revision import RevisionBridge

P74_PINS={'run.py':'8e7d7549ed2307625002a9afa2658bc471ea064151ea9b371b7b6fad42a70c20',
          'bridge.py':'84d02c5424cbfb19c59108d36597b65b9af3e503afe9d2befe5585c3c96580c8',
          'RESULTS.json':'d9c32cbb0c4777ac8a5fb3cd15fbe985f2cca62f1a0be7e244799f873596d1ed'}

def fixture(encoder,kernel,tokenizer,case,decls,mode):
    name,seed,source0,source1,f0,f1=case
    # Logical lineage mapping is explicit trusted fixture declaration, not
    # inferred from similarity and not authenticated by the native Registry.
    a=decls[0];b=dataclasses.replace(decls[1],source_id=a.source_id,revision=a.revision+1)
    reg=Registry();reg.add(a)
    owner=Bank();owner.sdr_column_usage.fill_(1.0);owner.apical_min_resonance=.25
    s=Session(owner,reg,tokenizer,encoder)
    p=s.packet(a);status,e=s.register(owner,(p,))
    req(status=='APPEND' and e.row==0,'old native row')
    f=RoleFrame(encoder,kernel,mode,'p81:'+name,source0,f0)
    return owner,reg,s,p,b,f

def expect(f,bridge=None):
    before=bridge.payload()if bridge else None
    try:f()
    except ValueError as ex:
        if bridge:req(bridge.payload()==before,'refusal changed historical/active physical payload')
        return str(ex)
    raise AssertionError('unsafe version action admitted')

def read_roles(b,owner,p):
    return {r:p74.p63.read_bytes(b.read_frame(owner,b.generation,p,r)['observed'])for r in ROLES}

def old_revoked(s,owner,p):
    # Reissuing packet at fresh global epoch cannot revive revoked occurrence.
    for q in (p,s.packet(p.receipt)):
        expect(lambda:s.scoped_read(owner,q))
    return True

def fixture_revoke_and_check(b,owner,reg,s,p,grant,epoch):
    anchor=s.anchor(p);q_sdr=ReadoutMath.compute_cortical_sdr2048(list(p.full_ids))
    with ReadLease(owner,s.scope,s.rows)as lease:
        d=lease.cleanup(owner,p.receipt.raw.decode(),p.receipt,anchor,q_sdr)
        req(d.authority and d.receipt is not None and d.execution_permitted is False,'old diagnostic current lease')
        req(lease.resolve(owner,d.vector,d.receipt)[0]==0,'old exact scoped row')
        reg.revoke(p.receipt.occurrence_id) # explicitly external fixture operation
        req(reg.epoch==epoch+1 and not reg.current(p.receipt),'actual registry revocation')
        # Check existing old issued receipt before any physical Bank changes.
        rr=lease.resolve(owner,d.vector,d.receipt)
        req(rr[0]is None and rr[2]=='revoked_or_changed_scope','same old native read lease revoked')
        fresh=lease.cleanup(owner,p.receipt.raw.decode(),p.receipt,anchor,q_sdr)
        req(fresh.status=='NO_AUTHORITY' and fresh.receipt is None and not fresh.execution_permitted,'revoked exact literal cleanup')
        expect(lambda:b.read_frame(owner,0,p,'RECIPIENT'),b)
        b.seal_revocation(owner,grant)
        old_revoked(s,owner,p)
        # Keep old lease object only until context exit; never reauthorize it.
    expect(lambda:lease.resolve(owner,d.vector,d.receipt))
    return rr[2]

def case_run(encoder,kernel,tokenizer,case,decls):
    name,seed,src0,src1,f0,f1=case
    owner,reg,s,p0,d1,frame=fixture(encoder,kernel,tokenizer,case,decls,'packed')
    control,creg,ref,q0,cnew,dense=fixture(encoder,kernel,tokenizer,case,decls,'full')
    b=RevisionBridge(s,frame,p0,d1,f1,'RECIPIENT');grant=b.grant_fixture()
    h=b.history_view();old_digest=owner.digest();lineage=s.scope._lease
    ref0,reads0=p74.p63.actual_reference(encoder,f0)
    req(read_roles(b,owner,p0)==p74.direct_read_roles(dense)==reads0 and p74.p63.tensor_bytes(frame.bundle())==ref0,'initial native packed/dense parity')
    req(owner.digest()==control.digest() and torch.equal(owner.w_ca3_attractors[0],p74.exact_anchor(encoder,p0)),'initial source Bank')
    old_epoch=reg.epoch
    reason=fixture_revoke_and_check(b,owner,reg,s,p0,grant,old_epoch)
    req(b.history_view()==h and not h.execution_permitted and owner.digest()==old_digest and b.generation==1,'historical exact nonexecuting')
    expect(lambda:b.read_frame(owner,1,p0,'RECIPIENT'),b)
    expect(lambda:b.restore_historical_active(owner,h),b)
    expect(lambda:b.bind_enrolled(owner,grant),b) # no new enrollment yet
    reg.add(d1) # explicit independent fixture grant outside bridge
    p1=b.bind_enrolled(owner,grant)
    req(b.generation==1 and owner.digest()==old_digest and p1.receipt is d1,'enrollment has no active role or Bank write')
    expect(lambda:b.read_bank(owner,1,p1),b)
    expect(lambda:b.read_frame(owner,1,p1,'RECIPIENT'),b)
    token=b.stage(owner,grant,p1,f1,encoder,kernel,'packed')
    req(b.history_view()==h and owner.digest()==old_digest,'pending historical preserved')
    expect(lambda:s.scoped_read(owner,p1))
    e,changed=b.commit(owner,grant,token,authorize_fixture=True)
    req(b.status=='ACTIVE_NEW' and b.generation==2 and b.history_view()==h and s.scope._lease is lineage,'active new same lineage, exact history')
    req(len(s.rows)==2 and e.row==1 and e.vector_sha==tsha(p74.exact_anchor(encoder,p1)),'native new version physical anchor')
    # Dense control follows identical EXTERNAL order, ordinary native append,
    # then mechanical dense edit of historical template (not authority).
    creg.revoke(q0.receipt.occurrence_id);creg.add(cnew)
    q1=ref.packet(cnew)
    status,ce=ref.register(control,(q1,));req(status=='APPEND' and ce.row==e.row,'control ordinary new scope append')
    dense.edit(dense.edit_ticket_fixture('RECIPIENT',q1.full_ids,f1),q1.full_ids,f1)
    r1,reads1=p74.p63.actual_reference(encoder,f1)
    got=read_roles(b,owner,p1)
    req(got==p74.direct_read_roles(dense)==reads1 and p74.p63.tensor_bytes(b._frame.bundle())==r1,'new active packed/dense read parity')
    req(owner.digest()==control.digest() and b.read_bank(owner,2,p1)['observed']==ref.scoped_read(control,q1,full_sdr=True),'native new Bank exact dense control')
    req(b.read_bank(owner,2,p1)['execution_permitted'] is False,'no execution')
    req(old_revoked(s,owner,p0) and b.history_view()==h and row_sha(owner,0)==h.row_sha,'old raw row retained and inaccessible')
    # Detached re-read of historical role artifact as bytes is possible, but
    # not attachable to the active bridge/read authority.
    detached=RoleFrame.restore(encoder,kernel,'packed',h.role_snapshot,b._historical_ticket)
    req(p74.direct_read_roles(detached)==reads0,'historical role bytes independently rebuildable')
    expect(lambda:b.read_frame(owner,0,p0,'RECIPIENT'),b)
    expect(lambda:b.read_frame(owner,2,p0,'RECIPIENT'),b)
    expect(lambda:b.restore_historical_active(owner,h),b)
    expect(lambda:b.commit(owner,grant,token,authorize_fixture=True),b)
    expect(lambda:b.bind_enrolled(owner,grant),b)
    s.scope.close();ref.scope.close()
    return {'case':name,'seed':seed,'logical_source_id':p0.receipt.source_id,'old_scope':p0.receipt.scope,'new_scope':p1.receipt.scope,
            'old_revision':p0.receipt.revision,'new_revision':p1.receipt.revision,'old_occurrence':h.occurrence_id,'new_occurrence':p1.receipt.occurrence_id,
            'old_role_pin':h.role_pin,'old_row_sha':h.row_sha,'new_anchor_sha':e.vector_sha,
            'old_sites':p0.sites,'new_sites':p1.sites,'revocation_epoch':old_epoch+1,'enrollment_epoch':old_epoch+2,
            'old_actual_lease_resolve_reason':reason,'new_row':e.row,'rows_after':2,'new_generation':2,'historical_raw_row_and_frame_exact':True,
            'same_original_pilot_lineage':True,'native_bank_and_dense_role_exact':True,'active_and_historical_read_tuples':12,
            'execution_permitted':False,'packed_changed_coordinates':changed}

def controls(encoder,kernel,tokenizer,case,decls):
    _,_,src0,src1,f0,f1=case
    c=collections.Counter()
    def fresh():
        owner,reg,s,p,d,f=fixture(encoder,kernel,tokenizer,case,decls,'packed')
        b=RevisionBridge(s,f,p,d,f1,'RECIPIENT')
        return owner,reg,s,p,d,b,b.grant_fixture()
    def seal(owner,reg,s,p,d,b,g):
        reg.revoke(p.receipt.occurrence_id);b.seal_revocation(owner,g)
    def enroll(owner,reg,s,p,d,b,g):
        seal(owner,reg,s,p,d,b,g);reg.add(d);return b.bind_enrolled(owner,g)
    def staged(owner,reg,s,p,d,b,g):
        p1=enroll(owner,reg,s,p,d,b,g);t=b.stage(owner,g,p1,f1,encoder,kernel,'packed');return p1,t
    owner,reg,s,p,d,b,g=fresh()
    expect(lambda:b.seal_revocation(owner,g),b);c['no_external_revocation']+=1
    expect(lambda:b.seal_revocation(Bank(),g),b);c['foreign_owner']+=1
    expect(lambda:b.seal_revocation(owner,dataclasses.replace(g)),b);c['copied_grant']+=1
    s.scope.close()
    # Wrong external order cannot be normalized away or made atomic afterwards.
    owner,reg,s,p,d,b,g=fresh();reg.add(d);reg.revoke(p.receipt.occurrence_id)
    expect(lambda:b.seal_revocation(owner,g),b);expect(lambda:b.read_frame(owner,0,p,'RECIPIENT'),b)
    c['early_new_enrollment_refused']+=1;s.scope.close()
    for which in ('wrong_occurrence','copy_receipt'):
        owner,reg,s,p,d,b,g=fresh();seal(owner,reg,s,p,d,b,g)
        bad=dataclasses.replace(d,occurrence_id='other-occ')if which=='wrong_occurrence'else dataclasses.replace(d)
        reg.add(bad)
        expect(lambda:b.bind_enrolled(owner,g),b);req(b.history_view().execution_permitted is False,'wrong new attachment')
        c['enrollment_'+which+'_refused']+=1;s.scope.close()
    owner,reg,s,p,d,b,g=fresh();p1=enroll(owner,reg,s,p,d,b,g)
    expect(lambda:b.bind_enrolled(owner,g),b);c['duplicate_bind']+=1
    expect(lambda:b.stage(owner,g,dataclasses.replace(p1),f1,encoder,kernel,'packed'),b);c['copied_new_packet']+=1
    expect(lambda:b.stage(owner,g,p1,{**f1,'RECIPIENT':f0['RECIPIENT']},encoder,kernel,'packed'),b);c['wrong_role_span']+=1
    expect(lambda:b.stage(owner,g,p1,f1,encoder,kernel,'packed',inject='after_bank_stage'),b)
    req(b.status=='BLOCKED_NO_ACTIVE_VERSION' and b.history_view().execution_permitted is False and not reg.current(p.receipt),'stage failure retained revoked history')
    expect(lambda:b.stage(owner,g,p1,f1,encoder,kernel,'packed'),b);c['stage_failure_no_replay']+=1
    s.scope.close()
    # Duplicate ticket and explicit no-authority branch.
    owner,reg,s,p,d,b,g=fresh();p1,t=staged(owner,reg,s,p,d,b,g)
    expect(lambda:b.stage(owner,g,p1,f1,encoder,kernel,'packed'),b);c['duplicate_stage']+=1
    expect(lambda:b.commit(owner,g,dataclasses.replace(t),authorize_fixture=True),b);c['copied_ticket']+=1
    expect(lambda:b.commit(owner,g,t),b);c['missing_explicit_commit']+=1
    b.discard(owner,t);expect(lambda:b.commit(owner,g,t,authorize_fixture=True),b);c['discarded_ticket']+=1;s.scope.close()
    for point in ('after_bank_fields','after_bank_commit','after_frame_commit'):
        owner,reg,s,p,d,b,g=fresh();p1,t=staged(owner,reg,s,p,d,b,g);before=b.payload();epoch=reg.epoch;h=b.history_view()
        msg=expect(lambda:b.commit(owner,g,t,authorize_fixture=True,inject=point),b)
        req('injected'in msg and b.payload()==before and b.status=='BLOCKED_NO_ACTIVE_VERSION' and not reg.current(p.receipt) and reg.current(d) and reg.epoch==epoch and b.history_view()==h,'postrevocation local failure rollback')
        expect(lambda:s.scoped_read(owner,p1));expect(lambda:b.read_frame(owner,0,p,'RECIPIENT'),b)
        expect(lambda:b.restore_historical_active(owner,h),b)
        expect(lambda:b.commit(owner,g,t,authorize_fixture=True),b)
        c['rollback_'+point]+=1;s.scope.close()
    # Externally revoke new version after staging; no stale commit, keep revoked old.
    owner,reg,s,p,d,b,g=fresh();p1,t=staged(owner,reg,s,p,d,b,g);h=b.history_view();before=b.payload()
    reg.revoke(d.occurrence_id);epoch=reg.epoch
    expect(lambda:b.commit(owner,g,t,authorize_fixture=True),b);b.discard(owner,t)
    req(b.payload()==before and b.history_view()==h and reg.epoch==epoch and not reg.current(p.receipt) and not reg.current(d),'revoked-new stage rollback')
    c['new_revoked_pending_refused']+=1;s.scope.close()
    owner,reg,s,p,d,b,g=fresh();p1=enroll(owner,reg,s,p,d,b,g);reg.revoke(d.occurrence_id)
    expect(lambda:b.stage(owner,g,p1,f1,encoder,kernel,'packed'),b);c['new_revoked_before_stage']+=1;s.scope.close()
    # Tampered private stage only, never actual row mutation.
    for corrupt in ('usage','frame'):
        owner,reg,s,p,d,b,g=fresh();p1,t=staged(owner,reg,s,p,d,b,g)
        if corrupt=='usage':b._pending[1].delta[0]+=1.
        else:b._pending[2]._state=dataclasses.replace(b._pending[2]._state,source=(1,))
        expect(lambda:b.commit(owner,g,t,authorize_fixture=True),b);b.discard(owner,t);c['corrupt_'+corrupt]+=1;s.scope.close()
    # A successfully installed new version can itself be externally revoked;
    # neither old history nor current role frame remains authorized.
    owner,reg,s,p,d,b,g=fresh();p1,t=staged(owner,reg,s,p,d,b,g)
    b.commit(owner,g,t,authorize_fixture=True);after=b.payload();h=b.history_view()
    reg.revoke(d.occurrence_id)
    expect(lambda:b.read_frame(owner,b.generation,p1,'RECIPIENT'),b)
    expect(lambda:b.read_bank(owner,b.generation,p1),b)
    expect(lambda:b.restore_historical_active(owner,h),b)
    req(b.payload()==after and not reg.current(d) and not reg.current(p.receipt),'new active revoke reverted external authority or bytes')
    c['installed_new_revoked_reads_refused']+=1;s.scope.close()
    # Unexpected additional enrollment invalidates the observed +1 version boundary.
    owner,reg,s,p,d,b,g=fresh();seal(owner,reg,s,p,d,b,g);reg.add(d)
    reg.add(dataclasses.replace(d,scope='unrelated',source_id='unrelated',occurrence_id='unrelated'))
    expect(lambda:b.bind_enrolled(owner,g),b);c['unexpected_external_epoch_refused']+=1;s.scope.close()
    # Native Registry permits a same-scope new revision at a current source
    # ID after revoke, but P58/P64 append contract rejects duplicate scope.
    owner,reg,s,p,d,f=fixture(encoder,kernel,tokenizer,case,decls,'packed')
    wrong=dataclasses.replace(d,scope=p.receipt.scope,source_id=p.receipt.source_id,occurrence_id='same-scope-r1')
    expect(lambda:RevisionBridge(s,f,p,wrong,f1,'RECIPIENT'));c['same_scope_declared_version_refused']+=1
    before=owner.digest();reg.revoke(p.receipt.occurrence_id);reg.add(wrong)
    req(not reg.current(p.receipt) and reg.current(wrong),'native registry revision current but old revoked')
    np=s.packet(wrong); registrar=Registrar(s)
    msg=expect(lambda:registrar.begin(owner,np))
    req('repeated event'in msg and owner.digest()==before,'actual P64 same-scope append refusal')
    msg2=expect(lambda:s.register(owner,(np,)))
    req('event scope already bound'in msg2 and owner.digest()==before,'actual P58 same-scope append refusal')
    c['native_same_scope_revision_blocked']=1;s.scope.close()
    return dict(c)

def run(archive,assets):
    req(all(p74.file_sha(P74/k)==v for k,v in P74_PINS.items()),'exact P74 bridge/result pin')
    enc,kernel,tokenizer,cases,records=p74.verified_load(archive,assets);out=[];neg={};first={}
    for case in cases:
        decls=p74.declarations(tokenizer,case,records)
        out.append(case_run(enc[case[1]],kernel,tokenizer,case,decls))
        if case[1]not in first:first[case[1]]=case,decls
    for seed,(case,decls)in first.items():neg[str(seed)]=controls(enc[seed],kernel,tokenizer,case,decls)
    return {"scope":"actual disposable component explicit external revocation and independent new scope append; historical bytes no execution, no real fact lineage",
            "source_p74_pins":P74_PINS,"source_component_pins":p74.PINS,
            "release_permitted":False,"new_physical_ticks":0,"cases":out,"negative_cases":neg,
            "summary":{"actual_revocations":len(out),"revoked_old_native_same_lease_refusals":sum(r['old_actual_lease_resolve_reason']=='revoked_or_changed_scope'for r in out),
                       "independent_new_current_versions":len(out),"historical_raw_row_and_frame_bytes_exact":sum(r['historical_raw_row_and_frame_exact']for r in out),
                       "same_original_pilot_lineage":sum(r['same_original_pilot_lineage']for r in out),"exact_native_bank_and_dense_role":sum(r['native_bank_and_dense_role_exact']for r in out),
                       "active_and_historical_role_tuples":sum(r['active_and_historical_read_tuples']for r in out),"negative_checks":sum(sum(z.values())for z in neg.values()),
                       "actual_same_scope_version_append_blocked":sum(z['native_same_scope_revision_blocked']for z in neg.values())}}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    res=run(a.archive,a.assets);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(res["summary"],sort_keys=True),flush=True)
