#!/usr/bin/env python3
"""Y04 actual contextual source-to-answer learning, fixed address and changing partner.
Anchor role is explicitly separate from answer role. No answer-based routing.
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

SEEDS=(2971,2999)
MODES=('factorized','raw','sham','off')
FACTOR_SHA='d45e92956024c6a55d4f130c945d939bf4268e72eeeb1b9736376afc0f837750'

def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()

def design():
    events=[];truth={};groups=[];train_a=[];held_a=[];train_b=[];held_b=[]
    for i,(anchor,role)in enumerate((('Liam','giver'),('Nora','receiver'),('Nora','giver'),('Liam','receiver'))):
        partner_group=('Nora','Owen','Sara')if anchor=='Liam'else('Liam','Sara','Owen')
        other=rp.ROLES[1-rp.ROLES.index(role)];group=dict(anchor=anchor,anchor_role=role,answer_role=other,partners=partner_group,A_train=[],A_held=[],B_train=[],B_held=[])
        for j,partner in enumerate(partner_group):
            phase='A'if j<2 else'B';giver,receiver=(anchor,partner)if role=='giver'else(partner,anchor)
            for k,split in enumerate(('train','heldout')):
                sid=f'{phase}-{i}-{j}-{split}'
                # Explicit independently supplied memory anchor; question asks OTHER observed role.
                # No occurrence of the requested answer is added by the teacher to the input.
                if k==0:prompt=f'{giver} gave a note to {receiver}. Using the {role} as anchor, name the {other}.'
                else:prompt=f'{receiver} was handed a message by {giver}. From the {role}, identify the {other}.'
                raw=prompt.encode();event=rp.SourceEvent(sid,0,raw,split,k,role,(rp.span(raw,giver,'giver'),rp.span(raw,receiver,'receiver')))
                req(event.selected().literal==anchor and event.selected().role==role,'explicit source-only anchor')
                events.append(event);truth[sid]=partner;group[f'{phase}_{"train"if k==0 else "held"}'].append(sid)
                (train_a if k==0 and phase=='A'else held_a if phase=='A'else train_b if k==0 else held_b).append(sid)
        groups.append(group)
    events.extend(e for e in sp.panel()if e.source_id in sp.NEGATIVE)
    req(len(events)==27 and len({e.raw for e in events})==27 and len(train_a)==len(held_a)==8 and len(train_b)==len(held_b)==4,'fixed source and answer panel')
    return tuple(events),truth,dict(groups=groups,train_a=train_a,held_a=held_a,train_b=train_b,held_b=held_b,negative=sp.NEGATIVE)

def freeze(core,events,truth):
    rows=[]
    for e in events:
        response=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));req(p and orig.ar.EOS not in p,'actual source BPE')
        out=tuple(core.encode_text(response))if response is not None else()
        if response is not None:req(out==(sp.NAME_IDS[sp.NAMES.index(response)],),'exact original full BPE identity token')
        rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=response,response_ids=out,split=e.split,word=response,source_role=e.requested_role,template=e.template))
    req(len({r['prompt_ids']for r in rows})==27,'distinct actual BPE source');return rp.declaration(events),rows

def schedule(keys,wave,repeats=2):
    out=[]
    for j in range(repeats):
        offset=(wave*3+j*5)%len(keys);out.extend(keys[(i+offset)%len(keys)]for i in range(len(keys)))
    req(len(out)==repeats*len(keys)and all(out.count(k)==repeats for k in keys),'balanced training schedule')
    return out

def run(a,emit):
    req(all(sha(Path(m.__file__).read_bytes())==h for m,h in(prior.PINS|orig.PINS).items()),'exact inherited helper pins')
    import factorized as factor
    req(sha(Path(factor.__file__).read_bytes())==FACTOR_SHA and sha(Path(tr.__file__).read_bytes())==factor.PARENT_SHA,'exact candidate and parent')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();req(orig.ar.available()>=5033165,'resource start')
    def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1572864,'bounded disposable owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events,truth,d=design();decl,rows=freeze(core,events,truth);mapping={r['key']:r for r in rows};pin=nr.digest(core);req(core.chemistry.tick==0,'native pristine clock')
        emit(dict(stage='start',seed=a.seed,mode=a.mode,source=orig.ar.RUNTIME,owner=pin,cases=rows,source_declaration=decl,design=d,explicit_anchor_not_answer=True,acquisition_claim=False))
        writer=sw.ScopedWriter(core,events);controller=sq.QueryController(core,writer,'stable_role',emit)
        query=FactorizedTransport(controller,emit)if a.mode=='factorized'else tr.ContextTransport(controller,'context'if a.mode=='raw'else a.mode,emit)
        def panel(keys,tag):return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,a.mode,query,emit,guard,max_tokens=2)
        def checkpoint(tag):
            emit(dict(stage='anchor',tag=tag,owner=nr.digest(core),w=nr.data_sha256(core.spiking_language_loop.w_projector),sidecar=writer._digest_rows(),bank=capture_bank(writer.ro).digest(),physical_clock=int(core.chemistry.tick),rows=[dict(row=i,key=r.receipt.key,query_sha=sha(r.query.tobytes()),occurrence=r.receipt.occurrence_id)for i,r in enumerate(writer.rows)]))
        pre=panel(d['held_a'],'pre-A');checkpoint('pre-A')
        for wave in (1,2,3):
            keys=schedule(d['train_a'],wave);orig.train_wave(core,Flat,[mapping[k]for k in keys],Pair,wave,a.mode,writer,query,emit,nr,guard);checkpoint(f'A-wave-{wave}')
        req(core.chemistry.tick==480 and len(writer.rows)==4,'actual A training clock and stable key count')
        train=panel(d['train_a'],'post-A-train');held=panel(d['held_a'],'post-A-held');neg=panel(d['negative'],'post-A-negative');checkpoint('post-A')
        req(all(not any(e['stage']=='scoped_cleanup'and e['authority']for e in r['scoped'])for r in neg.values()),'unsupported false source authority')
        gained=[k for k in d['held_a']if pre[k]['exact']is False and pre[k]['ranks'][0]['eventful']and held[k]['exact']is True]
        paired=[g['A_held']for g in d['groups']if all(k in gained for k in g['A_held'])]
        # B is allowed only after real held pair acquisition; never infer retention from a failed A.
        emit(dict(stage='A_result',held_exact=sum(r['exact']is True for r in held.values()),train_exact=sum(r['exact']is True for r in train.values()),initial_held_exact=sum(r['exact']is True for r in pre.values()),gained=gained,paired_acquired=paired,B_gate=bool(paired),release_permitted=False))
        if paired:
            bpre=panel(d['held_b'],'pre-B')
            for wave in (4,5):
                keys=schedule(d['train_b'],wave);orig.train_wave(core,Flat,[mapping[k]for k in keys],Pair,wave,a.mode,writer,query,emit,nr,guard);checkpoint(f'B-wave-{wave}')
            req(core.chemistry.tick==640 and len(writer.rows)==4,'actual B budget and stable key count')
            aafter=panel(d['held_a'],'post-B-A');bafter=panel(d['held_b'],'post-B-B');checkpoint('post-B')
            emit(dict(stage='B_result',old_acquired=len(gained),old_acquired_retained=sum(aafter[k]['exact']is True for k in gained),old_pairs_retained=sum(all(aafter[k]['exact']is True for k in pair)for pair in paired),old_all_exact=sum(r['exact']is True for r in aafter.values()),new_exact=sum(r['exact']is True for r in bafter.values()),new_gained=sum(bpre[k]['exact']is False and bpre[k]['ranks'][0]['eventful']and bafter[k]['exact']is True for k in d['held_b']),release_permitted=False))
        emit(dict(stage='terminal',status='COMPLETE',seed=a.seed,mode=a.mode,owner=nr.digest(core),physical_train_ticks=int(core.chemistry.tick),rows=len(writer.rows),B_started=bool(paired),release_permitted=False,execution_permitted=False,wall_s=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    finally:
        if writer is not None:writer.close()
        core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique evidence path')
    with a.out.open('x')as f:
        def emit(row):
            line=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=180*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',seed=a.seed,mode=a.mode,error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
