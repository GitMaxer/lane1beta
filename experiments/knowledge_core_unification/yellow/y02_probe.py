#!/usr/bin/env python3
"""Y02: paired actual native context transport, same trained disposable owner.
No external readout fit, source gate changes, main writes, or default activation.
"""
from __future__ import annotations
import argparse, hashlib, json, random, resource, time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import stable_preflight as prior
import stable_source_panel as sp
import stable_scoped_query as sq
import scoped_writer as sw
import transport as tr
from pilot_scope import capture_bank

SEEDS=(2947,2953)
MODES=('off','context','sham')
KNOWN=sp.TRAIN+sp.WRAPPER+sp.HELD_KNOWN
UNKNOWN=sp.HELD_UNKNOWN+sp.NEGATIVE
PARTNER_REVOKE=sp.WRAPPER[0]
ROW_REVOKE=sp.TRAIN[0]
ROOT=Path(__file__).resolve().parents[1]

def req(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(x): return hashlib.sha256(x).hexdigest()

def run(a,emit):
    req(all(sha(Path(m.__file__).read_bytes())==h for m,h in (prior.PINS|orig.PINS).items()),'exact inherited helper pins')
    req(sha(Path(tr.__file__).read_bytes())==a.transport_sha,'exact candidate source pin')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    req(orig.ar.available()>=5033165,'resource start')
    def guard():
        req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1572864,'bounded disposable owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=sp.panel();decl,rows=prior.freeze(core,events);mapping={r['key']:r for r in rows}
        pin=nr.digest(core);req(core.chemistry.tick==0,'native pristine clock')
        emit(dict(stage='start',seed=a.seed,source=orig.ar.RUNTIME,transport_sha=a.transport_sha,owner=pin,cases=rows,source_declaration=decl,design=dict(known=KNOWN,unknown=UNKNOWN,modes=MODES,partner_revoke=PARTNER_REVOKE,row_revoke=ROW_REVOKE,decision_cap=1,training_lessons=4)))
        writer=sw.ScopedWriter(core,events);controller=sq.QueryController(core,writer,'stable_role',emit)
        trained=orig.train_wave(core,Flat,[mapping[k]for k in sp.TRAIN],Pair,1,'stable_role',writer,controller,emit,nr,guard)
        req(trained['physical_ticks']==40 and core.chemistry.tick==40 and len(writer.rows)==4,'fixed actual training/readout anchor')
        post=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);side=writer._digest_rows();bank=capture_bank(writer.ro).digest()
        emit(dict(stage='trained_anchor',owner=post,w=w,sidecar=side,bank=bank,rows=[dict(row=i,key=r.receipt.key,query_sha=sha(r.query.tobytes()),occurrence=r.receipt.occurrence_id)for i,r in enumerate(writer.rows)]))
        wrappers={mode:tr.ContextTransport(controller,mode,emit) for mode in MODES}
        def evaluate(key,mode,tag):
            captured=[];mixes=[];transmit=core._transmit_temporal_vector;mix=tr.mix_native
            def actual_transmit(x):
                y=transmit(x);captured.append(dict(tick=int(core.chemistry.tick),input=orig.cap.tensor(x),output=orig.cap.tensor(y)));return y
            def actual_mix(x,r,mode='context'):
                y,ok=mix(x,r,mode);mixes.append(dict(mode=mode,applied=ok,input=orig.cap.tensor(x),residual=orig.cap.tensor(r),output=orig.cap.tensor(y)));return y,ok
            # Capture only the tensors that really go through the native transmitter/mix.
            # The original pilot observer itself still captures the real physical ticks and full logits.
            with orig.ar.hook(core,'_transmit_temporal_vector',actual_transmit),orig.ar.hook(tr,'mix_native',actual_mix):
                out=orig.panel(core,Flat,[mapping[key]],ids,nr,observe,GenerationCase,score_raw,tag,mode,wrappers[mode],emit,guard,max_tokens=1)[key]
            req(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==40 and writer._digest_rows()==side and capture_bank(writer.ro).digest()==bank,'exact native owner/clock/W/bank rollback')
            emit(dict(stage='transport_capture',tag=tag,key=key,mode=mode,transmissions=captured,mixes=mixes))
            return out
        # Balanced cyclic order across keys; all three modes evaluated on the same restored owner.
        for i,k in enumerate(KNOWN+UNKNOWN):
            for m in MODES[i%3:]+MODES[:i%3]: evaluate(k,m,'known' if k in KNOWN else 'unsupported')
        event=writer.events[PARTNER_REVOKE];partner=next(o for o in event.occurrences if o.role!=event.requested_role)
        partner_receipt=writer.receipts[(event.source_id,partner)];writer.registry.revoke(partner_receipt.occurrence_id)
        emit(dict(stage='revocation',tag='partner_revoked',occurrence=partner_receipt.occurrence_id,registry_epoch=writer.registry.epoch))
        for m in MODES:evaluate(PARTNER_REVOKE,m,'partner_revoked')
        event=writer.events[ROW_REVOKE];receipt=writer.receipts[(event.source_id,event.selected())];writer.registry.revoke(receipt.occurrence_id)
        emit(dict(stage='revocation',tag='row_revoked',occurrence=receipt.occurrence_id,registry_epoch=writer.registry.epoch))
        for m in MODES:evaluate(ROW_REVOKE,m,'row_revoked')
        emit(dict(stage='terminal',status='COMPLETE',seed=a.seed,owner=post,w=w,bank=bank,sidecar=side,rows=len(writer.rows),physical_train_ticks=40,acquisition_claim=False,execution_permitted=False,release_permitted=False,wall_s=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    finally:
        if writer is not None:writer.close()
        core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--transport-sha',required=True);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    req(not a.out.exists(),'unique evidence path')
    with a.out.open('x')as f:
        def emit(row):
            line=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=150*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:
            emit(dict(stage='terminal',status='FAIL',seed=a.seed,error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise

if __name__=='__main__':main()
