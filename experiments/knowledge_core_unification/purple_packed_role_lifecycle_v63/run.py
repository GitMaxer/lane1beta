"""Fixed actual native component lifecycle qualification and separately timed cost."""
from __future__ import annotations

import argparse
import collections
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import sdr
from lifecycle import (RoleFrame, Kernel, ROLES, D, SHAPE, native, native_encode,
                       jam, sha_token_ids, digest, require, MAGIC, RestoreTicket)

PINS = {
    'archive':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a',
    'native_role':'aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed',
    'native_encoder':'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
    'vocab':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
    'merges':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
}
ACT=(5679,11864,17555)
PASS=(3940,8672,17455)
MODES=('full','delta','packed')


def parse(ids,f):
    # Exact same fixed grammar as P53. Not a classifier/general parser.
    require(ids[0]==383 and ids[-1]==13,'grammar')
    body=ids[1:-1]
    if ACT[f] in body:
        i=body.index(ACT[f]);require(body[i+1]==262,'active separator')
        a,p=body[:i],body[i+2:]
    else:
        i=body.index(318);require(body[i:i+4]==[318,PASS[f],416,262],'passive separator')
        p,a=body[:i],body[i+4:]
    require(bool(a) and bool(p),'nonempty source span')
    return {'AGENT':a,'ACTION':[ACT[f]],'RECIPIENT':p,'OBJECT':[13]}


def tensor_bytes(t):
    return t.detach().contiguous().numpy().tobytes()


def signature(enc):
    return [digest(tensor_bytes(getattr(enc,k))) for k in ('base_active_bins','w_proj','module_offsets')]+[
        digest(jam(enc.bpe_children)),digest(jam(enc.vocab))]


def frame_coded(e,f):
    return {r:torch.from_numpy(native_encode(e,tuple(f[r])).astype(np.float32)) for r in ROLES}


def actual_reference(e,frame):
    code=frame_coded(e,frame)
    bundle=native.bundle_roles(code)
    rows={}
    for r in ROLES:
        raw=native.unbind_role(bundle,r)
        scores=tuple(int(torch.dot(raw.reshape(D),2*code[k]-1)) for k in ROLES)
        winner=scores.index(max(scores))
        trace=native.role_trace(code,r)
        # Explicit comparison to the native cleanup basis. Ties are first-index.
        assert torch.equal(native._project_to_sparse_basis(raw,tuple(code.values())),code[ROLES[winner]].reshape(SHAPE))
        column=native.token_code_to_projector_column(trace,516)
        rows[r]=(tensor_bytes(raw),scores,winner,tensor_bytes(trace),tensor_bytes(column))
    return tensor_bytes(bundle),rows


def read_bytes(r):
    return tensor_bytes(r.unbound),r.scores,r.winner,tensor_bytes(r.trace),tensor_bytes(r.column)


def refusal(call, record=None):
    before=record.snapshot() if record is not None else None
    try:call()
    except ValueError:
        if record is not None:assert record.snapshot()==before
    else:raise AssertionError('unsafe operation admitted')


def load(archive,assets):
    files={'archive':archive,'native_role':Path(native.__file__),'native_encoder':Path(sdr.__file__),
           'vocab':assets/'vocab.json','merges':assets/'merges.txt'}
    for k,p in files.items():require(digest(p.read_bytes())==PINS[k],k+' hash')
    torch.set_num_threads(1)
    enc={s:CompositionalVSABPEEncoder(str(files['vocab']),str(files['merges']),seed=s) for s in (71,72)}
    kernel=Kernel()
    cases=[]
    with gzip.open(archive) as f:
        for i,x in enumerate(json.load(f)['results']):
            if x['kind']!='replacement':continue
            source0,source1=[row['ids'] for row in x['raw_guard']['rows']]
            frame0,frame1=parse(source0,x['family']),parse(source1,x['family'])
            require(frame0['RECIPIENT']!=frame1['RECIPIENT'],'actual replacement')
            cases.append((str(i),x['seed'],source0,source1,frame0,frame1))
    require(len(cases)==60,'fixed archive denominator')
    return enc,kernel,cases


def rehash(blob):
    return blob + hashlib.sha256(blob).digest()


def verify(enc,kernel,cases):
    c=collections.Counter();cost={m:collections.defaultdict(list) for m in MODES};cases_out=[]
    initial={s:signature(e) for s,e in enc.items()}
    for name,seed,source0,source1,f0,f1 in cases:
        e=enc[seed];ref0,rows0=actual_reference(e,f0);ref1,rows1=actual_reference(e,f1)
        records={m:RoleFrame(e,kernel,m,name,source0,f0) for m in MODES}
        p=records['packed'];p_old=p.snapshot();receipt0=p.restore_ticket_fixture()
        for m,r in records.items():
            before_data=r.data()
            c[m+'_initial_bundle_exact']+=int(tensor_bytes(r.bundle())==ref0)
            for role in ROLES:
                c[m+'_initial_read_exact']+=int(read_bytes(r.read(name,0,role))==rows0[role])
            ticket=r.edit_ticket_fixture('RECIPIENT',source1,f1)
            changes=r.edit(ticket,source1,f1)
            c[m+'_changed_support_total']+=changes
            c[m+'_edited_bundle_exact']+=int(tensor_bytes(r.bundle())==ref1)
            c[m+'_untouched_slot_exact']+=sum(a==b for i,(a,b) in enumerate(zip(before_data[0],r.data()[0])) if i!=2)
            for role in ROLES:
                got=read_bytes(r.read(name,1,role));c[m+'_edited_read_exact']+=int(got==rows1[role])
                if role!='RECIPIENT':
                    c[m+'_retained_trace_column_exact']+=int(got[3:]==rows0[role][3:])
                    c[m+'_retained_raw_changed']+=int(got[0]!=rows0[role][0])
                else:
                    c[m+'_edited_trace_changed']+=int(got[3]!=rows0[role][3])
            restored=RoleFrame.restore(e,kernel,m,r.snapshot(),r.restore_ticket_fixture())
            c[m+'_snapshot_exact']+=int(restored.snapshot()==r.snapshot())
            c[m+'_restored_read_exact']+=sum(read_bytes(restored.read(name,1,role))==rows1[role] for role in ROLES)
            restored.edit(restored.edit_ticket_fixture('RECIPIENT',source0,f0),source0,f0)
            c[m+'_inverse_data_exact']+=int(restored.data()==before_data)
            c[m+'_inverse_read_exact']+=sum(read_bytes(restored.read(name,2,role))==rows0[role] for role in ROLES)
            cost[m]['tensor_payload_bytes'].append(r.tensor_payload_bytes())
            cost[m]['snapshot_bytes'].append(len(r.snapshot()))
            cost[m]['changed_support'].append(changes)
        # Invalid attempts are made on a fresh packed state; both stale replay
        # and corrupted new-payload restoration must leave parent immutable.
        q=RoleFrame(e,kernel,'packed',name,source0,f0)
        t=q.edit_ticket_fixture('RECIPIENT',source1,f1)
        for kw in ({'owner':'other'},{'epoch':True},{'epoch':1},{'old_pin':'0'*64},
                   {'role':'AGENT'},{'new_source_sha':'0'*64},{'new_frame_sha':'0'*64}):
            refusal(lambda:q.edit(replace(t,**kw),source1,f1),q);c['bad_edit_refused']+=1
        multi=dict(f1,AGENT=[1])
        mt=q.edit_ticket_fixture('RECIPIENT',source1,multi)
        refusal(lambda:q.edit(mt,source1,multi),q);c['overlap_refused']+=1
        refusal(lambda:q.edit(t,source1,dict(f1,OBJECT=[e.vocab_size])),q);c['invalid_token_refused']+=1
        q.edit(t,source1,f1)
        refusal(lambda:q.edit(t,source1,f1),q);c['replay_refused']+=1
        for owner,epoch,role in [('other',1,'RECIPIENT'),(name,0,'AGENT'),(name,True,'OBJECT'),(name,1,'OTHER')]:
            refusal(lambda:q.read(owner,epoch,role),q);c['bad_read_refused']+=1
        z=q.snapshot();rt=q.restore_ticket_fixture()
        corrupted=bytearray(z);corrupted[-33]^=1
        for data,receipt in [(bytes(corrupted),rt),(z[:-1],rt),(z+b'\x00',rt),
                            (z,replace(rt,owner='other')),(z,replace(rt,epoch=0)),
                            (z,replace(rt,source_sha='0'*64)),(z,receipt0),(p_old,rt),
                            (rehash(bytes(corrupted[:-32])),replace(rt,pin=rehash(bytes(corrupted[:-32]))[-32:].hex()))]:
            refusal(lambda:RoleFrame.restore(e,kernel,'packed',data,receipt),q);c['bad_restore_refused']+=1
        # Consistent rehash with forged operator or trailing bytes still fails
        # canonical contract, even though external digest is fixture-updated.
        n=int.from_bytes(z[len(MAGIC):len(MAGIC)+4],'big');off=len(MAGIC)+4
        h=json.loads(z[off:off+n]);h['operator']='0'*64
        header=jam(h);bad=rehash(MAGIC+len(header).to_bytes(4,'big')+header+z[off+n:-32])
        refusal(lambda:RoleFrame.restore(e,kernel,'packed',bad,replace(rt,pin=bad[-32:].hex())),q);c['wrong_operator_refused']+=1
        trailing=rehash(z[:-32]+b'\0')
        refusal(lambda:RoleFrame.restore(e,kernel,'packed',trailing,replace(rt,pin=trailing[-32:].hex())),q);c['trailing_refused']+=1
        cases_out.append({'case':name,'seed':seed,'source_sha':[sha_token_ids(source0),sha_token_ids(source1)],
                          'packed_snapshot_sha':q.snapshot()[-32:].hex(),'changed_support':changes})
    for m in MODES:
        expected={'initial_bundle_exact':60,'initial_read_exact':240,'edited_bundle_exact':60,'edited_read_exact':240,
            'untouched_slot_exact':180,'retained_trace_column_exact':180,'retained_raw_changed':180,
            'edited_trace_changed':60,'snapshot_exact':60,'restored_read_exact':240,
            'inverse_data_exact':60,'inverse_read_exact':240}
        for key,value in expected.items():require(c[m+'_'+key]==value,m+' '+key)
    # Targeted native BPE order aliases and intentionally repeated identical
    # spans. A repeated code is not by itself a semantic duplicate.
    for s,e in enc.items():
        f0={'AGENT':[6253],'ACTION':[5679],'RECIPIENT':[1097,26419],'OBJECT':[13]}
        f1=dict(f0,RECIPIENT=[26419,1097]);r=RoleFrame(e,kernel,'packed',str(s),[1,2],f0)
        refusal(lambda:r.edit(r.edit_ticket_fixture('RECIPIENT',[2,1],f1),[2,1],f1),r);c['same_role_order_alias_refused']+=1
        f2=dict(f0,RECIPIENT=f0['AGENT'])
        r.edit(r.edit_ticket_fixture('RECIPIENT',[3],f2),[3],f2);c['same_span_repeat_admitted']+=1
        review=RoleFrame.restore(e,kernel,'packed',r.snapshot(),r.restore_ticket_fixture())
        rb,reads=actual_reference(e,f2);assert tensor_bytes(review.bundle())==rb
        assert all(read_bytes(review.read(str(s),1,role))==reads[role] for role in ROLES)
        f0={'AGENT':[1097,26419],'ACTION':[5679],'RECIPIENT':[6253],'OBJECT':[13]}
        f1=dict(f0,RECIPIENT=[26419,1097]);r=RoleFrame(e,kernel,'packed',str(s),[4],f0)
        refusal(lambda:r.edit(r.edit_ticket_fixture('RECIPIENT',[5],f1),[5],f1),r);c['cross_slot_collision_refused']+=1
        refusal(lambda:RoleFrame(e,kernel,'packed',str(s),[5],f1));c['initial_collision_refused']+=1
    c['encoder_static_tables_exact']=sum(signature(enc[s])==sig for s,sig in initial.items())
    assert c['encoder_static_tables_exact']==2
    cost={m:{k:{'min':min(v),'median':statistics.median(v),'max':max(v)} for k,v in z.items()} for m,z in cost.items()}
    required={'bad_edit_refused':420,'overlap_refused':60,'invalid_token_refused':60,'replay_refused':60,'bad_read_refused':240,
              'bad_restore_refused':540,'wrong_operator_refused':60,'trailing_refused':60,
              'same_role_order_alias_refused':2,'same_span_repeat_admitted':2,'cross_slot_collision_refused':2,'initial_collision_refused':2}
    for k,v in required.items():require(c[k]==v,k)
    return {'scope':'actual pinned CPU native encoder + role arithmetic, archive source cases, not physical owner/SLL/answer authority',
            'pins':PINS,'operator_sha256':kernel.operator_sha,'counts':dict(c),'storage':cost,
            'shared_compiled_kernel_bytes':kernel.nbytes,'cases':cases_out}


def lifecycle(enc,kernel,mode,cases):
    # Full fair operation count; no cached read results. All outputs already
    # independently verified. Timing includes external-fixture receipt creation
    # and hashing, native BPE frame construction, and snapshot qualification.
    checksum=0
    for name,seed,source0,source1,f0,f1 in cases:
        e=enc[seed]
        rec=RoleFrame(e,kernel,mode,name,source0,f0)
        rec.edit(rec.edit_ticket_fixture('RECIPIENT',source1,f1),source1,f1)
        for role in ROLES:checksum+=rec.read(name,1,role).winner
        data=rec.snapshot();ticket=rec.restore_ticket_fixture()
        restored=RoleFrame.restore(e,kernel,mode,data,ticket)
        restored.edit(restored.edit_ticket_fixture('RECIPIENT',source0,f0),source0,f0)
        for role in ROLES:checksum+=restored.read(name,2,role).winner
    return checksum


def benchmark(enc,kernel,cases):
    # Rotate arm order each pass to reduce fixed order bias. Same 60 cases,
    # same full lifecycle operation count per arm; shared native encoders.
    measurements={m:[] for m in MODES};checks={m:[] for m in MODES}
    for i in range(10):
        for m in MODES[i%3:]+MODES[:i%3]:
            t=time.perf_counter_ns();check=lifecycle(enc,kernel,m,cases);elapsed=(time.perf_counter_ns()-t)/1e9
            checks[m].append(check)
            if i>=3:measurements[m].append(elapsed)
    require(len({v for z in checks.values() for v in z})==1,'timed paths diverge')
    return {'scope':'component wall-time only; preprocess kernel and BPE tables excluded equally; shared CPU activity may affect times',
            'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
            'torch_threads':torch.get_num_threads(),'warmups_per_arm':3,'repetitions_per_arm':7,'cases_per_rep':len(cases),
            'timed_checksum':checks['packed'][0],
            'seconds':{m:{'all':x,'min':min(x),'median':statistics.median(x),'max':max(x)} for m,x in measurements.items()}}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path)
    a=p.parse_args();encoder,kernel,cases=load(a.archive,a.assets)
    a.out.write_text(json.dumps(verify(encoder,kernel,cases),indent=2,sort_keys=True)+'\n')
    if a.bench:a.bench.write_text(json.dumps(benchmark(encoder,kernel,cases),indent=2,sort_keys=True)+'\n')
