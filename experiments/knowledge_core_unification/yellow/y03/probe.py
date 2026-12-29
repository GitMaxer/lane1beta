#!/usr/bin/env python3
"""Y03 crossed actual source context: two partners × two wrappers per key.
Native owner and address acquisition unchanged; four paired read modes.
"""
from __future__ import annotations
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import stable_preflight as prior
import stable_source_panel as sp
import stable_scoped_query as sq
import scoped_writer as sw
import role_source_panel as rp
import transport as tr
from pilot_scope import capture_bank
from factorized import FactorizedTransport

SEEDS=(2963,2969)
MODES=('off','raw','factorized','sham')
NEGATIVE=sp.NEGATIVE
PARTNER_REVOKE=sp.WRAPPER[0]
ROW_REVOKE=sp.TRAIN[0]

def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()

def design():
    old={e.source_id:e for e in sp.panel()};truth=sp.teacher_inventory();events=[];known=[];groups=[]
    # Align each existing held context by its independently declared queried literal+role.
    for key in sp.TRAIN:
        a=old[key];o=a.selected();held=[old[k]for k in sp.HELD_KNOWN if old[k].requested_role==o.role and old[k].selected().literal==o.literal]
        req(len(held)==1,'fixed crossed source identity');h=held[0]
        w=old[key[:-1]+'1'];cross=[]
        for t in (0,1):
            v=rp.source_event(h.source_id[:-1]+str(t),'heldout',t,h.occurrences[0].literal,h.occurrences[1].literal,h.requested_role)
            truth[v.source_id]=truth[h.source_id];cross.append(v)
        block=(a,w,*cross);req(len({x.raw for x in block})==4 and all(x.selected().literal==o.literal and x.requested_role==o.role for x in block),'source role fixed across crossed contexts')
        events.extend(block);known.extend(x.source_id for x in block)
        groups.append(dict(source_key=(o.role,o.literal),partner_a=next(x.literal for x in a.occurrences if x.role!=o.role),partner_b=next(x.literal for x in h.occurrences if x.role!=o.role),cases=[x.source_id for x in block]))
    events.extend(old[k]for k in NEGATIVE)
    req(len(events)==19 and len({e.source_id for e in events})==len({e.raw for e in events})==19,'fixed source panel inventory')
    return tuple(events),truth,tuple(known),groups

def freeze(core,events,truth):
    rows=[]
    for e in events:
        response=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));req(p and orig.ar.EOS not in p,'actual source BPE')
        out=tuple(core.encode_text(response))if response is not None else()
        if response is not None:req(out==(sp.NAME_IDS[sp.NAMES.index(response)],),'exact original full BPE identity token')
        rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=response,response_ids=out,split=e.split,word=response,source_role=e.requested_role,template=e.template))
    req(len({r['prompt_ids']for r in rows})==19,'distinct actual BPE sources');return rp.declaration(events),rows

def run(a,emit):
    req(all(sha(Path(m.__file__).read_bytes())==h for m,h in(prior.PINS|orig.PINS).items()),'exact inherited helper pins')
    import factorized as factor
    req(sha(Path(factor.__file__).read_bytes())==a.factor_sha and sha(Path(tr.__file__).read_bytes())==factor.PARENT_SHA,'exact candidate and parent')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();req(orig.ar.available()>=5033165,'resource start')
    def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1572864,'bounded disposable owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events,truth,known,groups=design();decl,rows=freeze(core,events,truth);mapping={r['key']:r for r in rows};pin=nr.digest(core)
        req(core.chemistry.tick==0,'native pristine clock')
        emit(dict(stage='start',seed=a.seed,source=orig.ar.RUNTIME,factor_sha=a.factor_sha,owner=pin,cases=rows,source_declaration=decl,design=dict(known=known,negative=NEGATIVE,modes=MODES,groups=groups,partner_revoke=PARTNER_REVOKE,row_revoke=ROW_REVOKE,decision_cap=1,training_lessons=4)))
        writer=sw.ScopedWriter(core,events);controller=sq.QueryController(core,writer,'stable_role',emit)
        trained=orig.train_wave(core,Flat,[mapping[k]for k in sp.TRAIN],Pair,1,'stable_role',writer,controller,emit,nr,guard)
        req(trained['physical_ticks']==40 and core.chemistry.tick==40 and len(writer.rows)==4,'fixed actual training anchor')
        post=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);side=writer._digest_rows();bank=capture_bank(writer.ro).digest()
        emit(dict(stage='trained_anchor',owner=post,w=w,sidecar=side,bank=bank,rows=[dict(row=i,key=r.receipt.key,query_sha=sha(r.query.tobytes()),occurrence=r.receipt.occurrence_id)for i,r in enumerate(writer.rows)]))
        wrappers={'off':tr.ContextTransport(controller,'off',emit),'raw':tr.ContextTransport(controller,'context',emit),'factorized':FactorizedTransport(controller,emit),'sham':tr.ContextTransport(controller,'sham',emit)}
        def evaluate(key,mode,tag):
            captured=[];mixes=[];transmit=core._transmit_temporal_vector;mix=tr.mix_native
            def actual_transmit(x):
                y=transmit(x);captured.append(dict(tick=int(core.chemistry.tick),input=orig.cap.tensor(x),output=orig.cap.tensor(y)));return y
            def actual_mix(x,r,mode='context'):
                y,ok=mix(x,r,mode);mixes.append(dict(mode=mode,applied=ok,input=orig.cap.tensor(x),residual=orig.cap.tensor(r),output=orig.cap.tensor(y)));return y,ok
            with orig.ar.hook(core,'_transmit_temporal_vector',actual_transmit),orig.ar.hook(tr,'mix_native',actual_mix):
                out=orig.panel(core,Flat,[mapping[key]],ids,nr,observe,GenerationCase,score_raw,tag,mode,wrappers[mode],emit,guard,max_tokens=1)[key]
            req(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==40 and writer._digest_rows()==side and capture_bank(writer.ro).digest()==bank,'exact native owner/clock/W/bank rollback')
            emit(dict(stage='transport_capture',tag=tag,key=key,mode=mode,transmissions=captured,mixes=mixes));return out
        # Balanced cyclic order across successive source cases: all four modes see same restored owner.
        for i,k in enumerate(known+NEGATIVE):
            for m in MODES[i%4:]+MODES[:i%4]:evaluate(k,m,'known' if k in known else 'unsupported')
        event=writer.events[PARTNER_REVOKE];partner=next(o for o in event.occurrences if o.role!=event.requested_role);receipt=writer.receipts[(event.source_id,partner)];writer.registry.revoke(receipt.occurrence_id)
        emit(dict(stage='revocation',tag='partner_revoked',occurrence=receipt.occurrence_id,registry_epoch=writer.registry.epoch))
        for m in MODES:evaluate(PARTNER_REVOKE,m,'partner_revoked')
        event=writer.events[ROW_REVOKE];receipt=writer.receipts[(event.source_id,event.selected())];writer.registry.revoke(receipt.occurrence_id)
        emit(dict(stage='revocation',tag='row_revoked',occurrence=receipt.occurrence_id,registry_epoch=writer.registry.epoch))
        for m in MODES:evaluate(ROW_REVOKE,m,'row_revoked')
        emit(dict(stage='terminal',status='COMPLETE',seed=a.seed,owner=post,w=w,bank=bank,sidecar=side,rows=len(writer.rows),physical_train_ticks=40,acquisition_claim=False,execution_permitted=False,release_permitted=False,wall_s=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    finally:
        if writer is not None:writer.close()
        core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--factor-sha',required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique evidence path')
    with a.out.open('x')as f:
        def emit(row):
            line=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=150*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:
            emit(dict(stage='terminal',status='FAIL',seed=a.seed,error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
