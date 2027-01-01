"""One four-lesson actual native owner mechanical qualification, never default."""
import argparse,gzip,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import torch
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import panel as rp
import role_native_pilot as orig
from gate import ContinuationRelationQuery,verify_pins
from acquired_position_runner import available
from ziwago.organism.trainer_handoff import data_sha256

def compact(panel):
    rows={}
    for k,r in panel.items():
        rows[k]=dict(exact=r['exact'],actual=r['actual'],receipts=r['receipts'],
            ranks=[{x:v for x,v in z.items() if x!='score_f32_b64'}for z in r['ranks']],
            scoped=[z for z in r['scoped'] if z['stage'] in ('relation_selected','relation_apical','p60_retry_admission')],
            owner_after=r['owner_after'],sidecar_after=r['sidecar_after'])
    return rows

def run(a):
    verify_pins(a.repo);torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(2959);np.random.seed(2959);torch.manual_seed(2959)
    torch2,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    start=time.monotonic()
    def guard():
        if time.monotonic()-start>a.seconds or available()<1300*1024 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>2200*1024:
            raise RuntimeError('bounded native owner resource guard')
    if available()<2900*1024:raise RuntimeError('native start resource guard')
    rawhash=hashlib.sha256();line_count=0;writer=None
    with gzip.open(a.raw,'wb',compresslevel=2)as raw:
        def emit(x):
            nonlocal line_count
            b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
            rawhash.update(b);line_count+=1;raw.write(b)
        core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=2959,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        try:
            guard();ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
            events=rp.source_panel();facts=rp.observed_facts();rows=prep.freeze(core,events,facts);mapping={r['key']:r for r in rows}
            writer=rw.RelationWriter(core,events,facts);trainq=rq.RelationQuery(core,writer,'context',emit)
            emit(dict(stage='start',seed=2959,owner=nr.digest(core),scope='preflight four lessons; semantic efficacy not established'))
            actual=orig.train_wave(core,Flat,[mapping[k]for k in prep.TRAIN],Pair,1,'context',writer,trainq,emit,nr,guard)
            assert actual['physical_ticks']==40 and core.chemistry.tick==40
            assert len(writer.rows)==2 and writer.fact_bank.counts()['events']==4
            post=nr.digest(core);w=data_sha256(core.spiking_language_loop.w_projector)
            ordinary=rq.RelationQuery(core,writer,'fact',emit)
            candidate=ContinuationRelationQuery(core,writer,'fact',emit)
            keys=prep.HELD+prep.NEGATIVE
            arms={}
            for name,q in (('ordinary',ordinary),('candidate',candidate)):
                guard()
                panel=orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,name,'fact',q,emit,guard,max_tokens=2)
                arms[name]=compact(panel)
                assert nr.digest(core)==post and data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==40
                print('arm',name,'exact',sum(z['exact'] is True for z in arms[name].values()),'gate',sum(z['stage']=='p60_retry_admission'for r in arms[name].values() for z in r['scoped']),flush=True)
            for k,baseline in arms['ordinary'].items():
                candidate_r=arms['candidate'][k]
                # Treatment is strictly continuation; first complete outcome/receipts
                # must remain identical on the same restored owner.
                assert baseline['ranks'][0]==candidate_r['ranks'][0] and baseline['receipts'][0]==candidate_r['receipts'][0],k
                assert candidate_r['actual']['physical_ticks']<=baseline['actual']['physical_ticks'],k
                if k in prep.NEGATIVE:assert not any(z.get('admitted') is True for z in candidate_r['scoped'] if z['stage']=='p60_retry_admission')
            emit(dict(stage='terminal',owner=post,W=w,exact_restore=True,release=False,semantic_claim=False))
            return dict(seed=2959,train_ticks=actual['physical_ticks'],train_scored=actual['scored'],owner_exact_restore=True,held=prep.HELD,negative=prep.NEGATIVE,
                arms=arms,raw_sha256=rawhash.hexdigest(),raw_lines=line_count,release=False,scope='same native preflight owner, actual generated outcomes, not fresh independent semantic acquisition')
        finally:
            if writer is not None:writer.close()
            del core

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=600);a=p.parse_args()
    a.out.write_text(json.dumps(run(a),sort_keys=True,indent=2,allow_nan=False)+'\n')
