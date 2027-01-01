"""P93 actual native checkpoint restore through raw and compact envelope paths."""
from __future__ import annotations
import argparse,dataclasses,gc,json,resource,time
from pathlib import Path
import torch
from native_capture import measure,make_core,digest,state_summary,score_panel,fsha,require
from ziwago.organism.trainer_handoff import data_sha256
from sidecar import Codec,Sidecar,ScopeTicket,sha
import compact,composite,lifecycle,transport


def short(v):
    if v is None or type(v)in (str,int,bool,float):return v
    if isinstance(v,torch.Tensor):return {'type':'tensor','dtype':str(v.dtype),'shape':list(v.shape),'sha':data_sha256(v)}
    if isinstance(v,(dict,list,tuple)):return {'type':type(v).__name__,'len':len(v),'sha':data_sha256(v)}
    return {'type':type(v).__name__,'repr':repr(v)[:1000]}


def differences(a,b):
    """Strict complete framed digest comparison; localize only differing trees.
    No omitted fields. Compare source export and actual restored export.
    """
    out=[]
    def walk(x,y,path):
        if data_sha256(x)==data_sha256(y):return
        if type(x)is not type(y):out.append({'path':path,'source':short(x),'restored':short(y),'reason':'type'});return
        if isinstance(x,dict):
            X={data_sha256(k):k for k in x};Y={data_sha256(k):k for k in y}
            require(len(X)==len(x)and len(Y)==len(y),'native key digest uniqueness')
            for k in sorted(X.keys()-Y.keys()):out.append({'path':path+[repr(X[k])],'source':short(x[X[k]]),'restored':'missing','reason':'missing'})
            for k in sorted(Y.keys()-X.keys()):out.append({'path':path+[repr(Y[k])],'source':'missing','restored':short(y[Y[k]]),'reason':'extra'})
            for k in sorted(X.keys()&Y.keys()):walk(x[X[k]],y[Y[k]],path+[repr(X[k])])
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):out.append({'path':path,'source_length':len(x),'restored_length':len(y),'reason':'length'})
            for i,(p,q)in enumerate(zip(x,y)):walk(p,q,path+[i])
        else:out.append({'path':path,'source':short(x),'restored':short(y),'reason':'value'})
    walk(a,b,[]);return out


def verify_external(core,codec,folder,mode,meta):
    origin=digest(core);records=core.language_memory_records;c=0
    for i,r in enumerate(meta['observed_source_evidence']):
        rec=records[r['record_index']];require(data_sha256(rec)==r['record_sha'] and rec['observed_at']==r['observed_at'] and rec['pair_id']==r['pair_id'],'exact native record+UTC source match')
        p=folder/'attachments'/f'observed_{i:02d}.bin';t=ScopeTicket(r['scope'],r['packet_pin']);data=p.read_bytes()
        side=Sidecar.restore(codec,data,t)if mode=='canonical'else compact.restore(codec,data,t)
        require(side.original==r['prompt'].encode()and side.ids==tuple(r['ids'])and side.token_stream_sha==r['stream_sha'] and side.source_content_sha==r['content_sha'],'exact observed source packet')
        c+=1
    rm=meta['detached_archive_role'];fmt=rm['formats'][mode];raw=fmt['ticket'];ticket=composite.Ticket(raw['mode'],ScopeTicket(**raw['source']),lifecycle.RestoreTicket(**raw['role']),raw['envelope_pin'])
    kernel=composite.DenseKernelPin()if mode=='canonical'else lifecycle.Kernel()
    side,role=composite.restore(codec,core.vsa_encoder,kernel,(folder/'attachments/detached_archive_frame.bin').read_bytes(),ticket)
    require(side.scope==rm['scope'] and side.ids==tuple(rm['source_ids'])and side.witness_sha==rm['archive_q_sha'] and side.original==rm['original_text'].encode(),'independent archived source identity')
    receipts={}
    for r in lifecycle.ROLES:
        v=role.read(rm['scope'],0,r);receipts[r]={'raw_sha':sha(v.unbound.numpy().tobytes()),'scores':list(v.scores),'trace_sha':sha(v.trace.numpy().tobytes()),'column_sha':sha(v.column.numpy().tobytes())}
    require(receipts==fmt['read_receipts'],'detached external role native read parity')
    require(digest(core)==origin,'external attachment validation mutated native owner')
    require(not any(isinstance(v,(Sidecar,lifecycle.RoleFrame))for v in vars(core).values()),'unexpected owner sidecar field')
    return {'native_observed_source_records_exact':c,'detached_archive_role_reads_exact':4,'owner_unchanged':True,
            'authority':'attachment provenance external; no native role/fact owner integration'}


def check_native(core,source_payload,meta,label):
    summary=state_summary(core);expected=meta['native_owner'];strict=summary['strict_owner_sha']==expected['strict_owner_sha']
    require(summary['records_sha']==expected['records_sha'] and summary['provenance']==expected['provenance'],'exact native observed provenance including every timestamp')
    original=source_payload['core_runtime_state'];current=core.export_runtime_state(reuse_tensors=True,versions={})
    diff=differences(original,current)if not strict else[]
    require(bool(diff)==(not strict),'full owner mismatch localized')
    # Exact raw native full-vocab score parity is separate from strict owner.
    rows=score_panel(core,[r['prompt']for r in meta['native_free_scores']]);parity=rows==meta['native_free_scores']
    require(digest(core)==summary['strict_owner_sha'],'strict actual owner unchanged by evaluation')
    return {'label':label,'strict_original_owner_equal':strict,'actual':summary,'differences':diff,
            'full_vocab_score_panel_equal':parity,'free_scores':rows,'exact_timestamps':len(summary['provenance'])}


def run(capture,assets,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((capture/'owner_metadata.json').read_text());owner_sha=meta['native_owner']['strict_owner_sha']
    metrics=[];packs={};checks={};codec=Codec(assets/'vocab.json',assets/'merges.txt')
    for mode in ('canonical','compact'):
        folder=out/('envelope_'+mode);p,m=measure('pack_'+mode,lambda:transport.pack(capture,folder,mode));metrics.append(m);packs[mode]=p
        print(mode,'transport bytes',p['total_bytes'],'native plain',p['native_plain_bytes'],flush=True)
    target=out/'restore_target.pt'
    for mode in ('canonical','compact'):
        folder=out/('envelope_'+mode);pin=packs[mode]['manifest_pin']
        _,met=measure('first_unpack_'+mode,lambda:transport.unpack(folder,target,pin,owner_sha));metrics.append(met)
        require(fsha(target)==meta['native_file_sha'],'legacy native checkpoint bytes exact')
        # Same destination path for both legitimate stock restore operations,
        # not a path-field normalization. Distinct disposable target owners.
        core,met=measure('fresh_target_'+mode,lambda:make_core(out/('target_root_'+mode),assets,777));metrics.append(met)
        # Actual native public loader performs validation, migration, overlay.
        result,met=measure('production_load_'+mode,lambda:core.load_self_contained_checkpoint(target,strict_schema=True,mmap=True,transactional=True,trusted_sha256=meta['native_file_sha']));metrics.append(met)
        payload=torch.load(str(target),map_location='cpu',weights_only=True,mmap=True)
        require(data_sha256(payload['core_runtime_state'])==owner_sha,'exact native checkpoint runtime tree and source owner')
        check,met=measure('production_compare_'+mode,lambda:check_native(core,payload,meta,'production_'+mode));metrics.append(met)
        check['external_attachments']=verify_external(core,codec,folder,mode,meta)
        check['native_migrations']=getattr(core,'restore_migrations',None)
        check['validation_info']=result
        checks[mode]=check
        print(mode,'production strict',check['strict_original_owner_equal'],'differences',len(check['differences']),'score parity',check['full_vocab_score_panel_equal'],flush=True)
        # Exact native runtime-state restore is existing explicit strict in-
        # process state API, not a bypassed production deployment loader. This
        # local disposable application can restore exact original provenance.
        _,met=measure('native_exact_runtime_restore_'+mode,lambda:core.load_runtime_state(payload['core_runtime_state'],remove_missing_attributes=True,checkpoint_mmap=True));metrics.append(met)
        check2,met=measure('native_exact_runtime_compare_'+mode,lambda:check_native(core,payload,meta,'exact_runtime_'+mode));metrics.append(met)
        check2['external_attachments']=verify_external(core,codec,folder,mode,meta)
        checks[mode+'_exact_runtime']=check2
        print(mode,'exact state route strict',check2['strict_original_owner_equal'],'differences',len(check2['differences']),'score parity',check2['full_vocab_score_panel_equal'],flush=True)
        del payload,core;gc.collect()
        # Move our own verified extracted artifact, then next mode unpacks to
        # same target pathname. No overwritten native file.
        target.rename(out/(mode+'_verified_legacy.pt'))
    # Warm file transport repeat without claiming OS-cold first measurement.
    for mode in ('canonical','compact'):
        folder=out/('envelope_'+mode);warm=out/(mode+'_warm_replay.pt')
        _,met=measure('repeat_unpack_'+mode,lambda:transport.unpack(folder,warm,packs[mode]['manifest_pin'],owner_sha));metrics.append(met)
        require(fsha(warm)==meta['native_file_sha'],'warm unpack exact legacy bytes')
    # Native owner parity between two equally configured production load paths
    # must include all provenance; do not strip/normalize loaded checkpoint path.
    prod=checks['canonical']['actual']['strict_owner_sha']==checks['compact']['actual']['strict_owner_sha']
    exact=checks['canonical_exact_runtime']['actual']['strict_owner_sha']==checks['compact_exact_runtime']['actual']['strict_owner_sha']
    report={'scope':'actual stock native checkpoint+owner restoration and separate observed lexical evidence/archive-role attachment; no role-frame native ownership or fact authority',
            'source_metadata':meta,'packs':packs,'restore_checks':checks,'production_transport_owner_parity':prod,'exact_runtime_transport_owner_parity':exact,'metrics':metrics}
    (out/'results.json').write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False,default=str)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.capture,a.assets,a.out)
