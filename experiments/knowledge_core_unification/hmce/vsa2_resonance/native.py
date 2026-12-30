#!/usr/bin/env python3
"""Matched two-seed native Flat CPU acquisition and physical MESH readout.

Uses the original full GPT-2 BPE vocabulary, native training and independent
free rollout from Wave 3. No response token IDs enter semantic routing. Fit
views/transport on annotation-only source groups disjoint from native lessons.
"""
from __future__ import annotations
import argparse,contextlib,json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT),str(HERE.parent/'wave3'),str(HERE.parent/'wave2')]
import native_dendritic as w3
from ziwago.core.dendritic_binding import BranchProfile,BranchBinding
from ziwago.core.semantic_resonance import ResonanceBinding
from experiments.knowledge_core_unification.hmce.schema import INDEX
from experiments.knowledge_core_unification.hmce.vsa2_resonance.space import State,observation,fit,Bank,learn_metric,digest
from experiments.knowledge_core_unification.hmce.vsa2_resonance.resonance import learn_crossview,learn_transport
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

LABEL_MAP={w3.A:'warning',w3.B:'agent'}
MODES=('stock','branch','semantic','sham')
ORIGINAL_INPUTS=w3.make_inputs
ORIGINAL_EMIT=w3.emit
SESSION={}


def state(txt,p,r,bound):
    # Receipt's categories are proposals. Explicit mapping from the old chart
    # to HMCE labels; the raw native VSA vector is NOT a typed category vector.
    a=np.zeros((8,64));k=np.zeros((8,64),bool)
    if bound is not None:
        profile,receipt=bound
        def fill(i,cells):
            for label,name in LABEL_MAP.items():
                c=cells[w3.LABELS.index(label)]
                if c.sign:
                    j=INDEX[name];a[i,j]=c.sign;k[i,j]=True
        fill(0,r.cells)
        for v,(_,cells) in zip(p.views,r.views):
            if v.kind in ('text','sensor'):fill(1 if v.kind=='text' else 2,cells)
        # D4 evidence is an actual role-span/ordered participant observation;
        # its direction is a requested-role proposal, not proof of identity.
        if profile.known[3] and receipt.get('roles') is not None:
            j=INDEX['agent'];a[4,j]=profile.scores[3];k[4,j]=True
        # A registered exact source is an operational observation of sensory
        # provenance, NOT another vote for a categorical assertion.
        if profile.known[4]:a[5,INDEX['sensory']]=1.;k[5,INDEX['sensory']]=True
    return observation(a,k,digest(p.pin,r.model_pin,txt))


def setup(core):
    model,packets,receipts,cases=ORIGINAL_INPUTS(core)
    annotation=[];fit_packets={}
    for key,split,label,y,txt in w3.annotation_texts():
        if split!='fit':continue
        t=w3.canon(core,txt);fit_packets[t]=w3.packet(core,t);annotation.append((key,label,y,t))
    if set(fit_packets)&set(packets):raise RuntimeError('annotation/native source leak')
    compiler=w3.Compiler(model,core,fit_packets)
    rows=[];transport=[];classes={}
    for group,label,y,txt in annotation:
        p=fit_packets[txt];f=state(txt,p,model.predict(p),compiler.compile(txt))
        if not f.known.any():continue
        rows.append((group,f));classes.setdefault(f'{label}:{y}',[]).append((group,f))
        transport.append((group,f,np.asarray(p.views[1].payload,float)))
    if len(rows)<4:raise RuntimeError('insufficient qualified annotation observations')
    metric=learn_metric(rows,vertices=5);cross=learn_crossview(rows);native=learn_transport(transport)
    protos=[fit(label,r) for label,r in sorted(classes.items()) if len(r)>=2]
    if not protos:raise RuntimeError('no group-supported candidate prototypes')
    bank=Bank(protos,metric)
    SESSION.clear();SESSION.update(bank=bank,metric=metric,cross=cross,native=native,fit_count=len(rows),fit_classes={k:len(v) for k,v in classes.items()},version=digest(metric.version,cross.version,native.version),source_count=len(annotation))
    return model,packets,receipts,cases


def propose(txt,model,packets,receipts,adapter):
    src=adapter['compiler'].sources.get(txt);bound=adapter['profiles'].get(txt)
    if src is None or bound is None or txt not in packets or src.packet_pin!=packets[txt].pin or bound[0].source_pin!=src.pin or not model.current(packets[txt],receipts[txt]):
        p=BranchProfile('0'*64,'0'*64,(0.,)*7,(False,)*7);return p,p,None,dict(status='unbound',width=0)
    p,receipt=bound
    f=state(txt,packets[txt],receipts[txt],bound)
    bank=SESSION['bank'];route=bank.route(f,min_cells=2,margin=.01,max_score=.4,fine_threshold=1)
    recalled=bank.recall(route);hint=None;out=None
    # Candidate geometry never adds evidence on previously absent coordinates.
    # It can only contrast shared observed coordinates; no lookup of response.
    if recalled is not None:
        shared=f.known&recalled.known
        agreement=float(np.mean(np.square(f.values[shared]-recalled.values[shared]))) if shared.any() else 1.
        a=f.values.copy();a[shared]=.75*a[shared]+.25*recalled.values[shared]
        observed=observation(a,f.known,digest(f.sha,recalled.sha,'non_authoritative_resonance'))
        out=SESSION['cross'].project(observed,route.width,budget=8)
        if agreement<=.4:hint=SESSION['native'].project(observed,route.width,feedback=out)
    # D1/D2 sensory, D3/D4 relation, D5 provenance, D6 salience, D7
    # continuity retain EXISTING source qualification and per-owner event gate.
    # A bounded resonance factor only attenuates already-admitted semantic
    # branches; never set unknown/new knowledge or promote provenance.
    scores=list(p.scores)
    if out is not None and hint is not None:
        for channel,name in ((2,'agent'),(3,'agent'),(5,'warning')):
            j=INDEX[name]
            if p.known[channel] and out.known[j] and f.known[0,j]:
                scores[channel]*=max(.5,1.-.25*abs(float(out.delta[j])))
    altered=BranchProfile(p.source_pin,digest(p.model_pin,SESSION['version']),tuple(scores),p.known)
    altered.validate()
    return p,altered,hint,dict(status=route.status,width=route.width,reason=route.reason,candidate=route.candidate,known_cells=f.known.sum(1).tolist(),base_known=int(f.known[0].sum()),hint=hint is not None,feedback_active=0 if out is None else int(out.sdr.sum()),metric=SESSION['metric'].version,transport=SESSION['native'].version,authority=False)


@contextlib.contextmanager
def route_context(core,model,packets,receipts,adapter,mode,records,*,grant=True):
    names=('_prepare_language_query','_language_token_components');originals={n:getattr(core,n) for n in names};prior={n:(n in vars(core),vars(core).get(n)) for n in names}
    owners=tuple(c.dendrite for c in core.moe_cortex.columns);active=None;sessions=[]
    def prepare(prompt,*args,**kwargs):
        nonlocal active
        txt=prompt.strip();p,altered,hint,receipt=propose(txt,model,packets,receipts,adapter)
        chosen=altered if mode in ('semantic','sham') else p
        branch=BranchBinding(owners,chosen,mode='stock' if mode=='stock' else 'typed',grant=grant,max_mv=6.)
        h=None if hint is None else torch.from_numpy(hint.copy())
        resonance=ResonanceBinding(core,occurrence=p.source_pin,model=chosen.model_pin,hint=h,mode=mode if mode in ('stock','sham') else 'typed' if mode=='semantic' else 'stock',grant=grant,gain=.2)
        active=(branch,resonance);r=dict(prompt=txt,semantic=receipt,mode=mode,physical=[]);sessions.append((r,branch,resonance))
        with branch.activate(),resonance.activate():return originals[names[0]](prompt,*args,**kwargs)
    def token(*args,**kwargs):
        if active is None:return originals[names[1]](*args,**kwargs)
        b,r=active
        with b.activate(),r.activate():ret=originals[names[1]](*args,**kwargs)
        comp,out,l5,ids=ret;loop=core.spiking_language_loop;pos=int(args[2] if len(args)>2 else kwargs['pos'])
        # Native physical state and native scores measured, NOT rewritten.
        score=comp.get('mesh_decoder',comp.get('spiking'))
        frames=tuple(getattr(out,'zone_event_frames',()))
        sessions[-1][0]['physical'].append(dict(position=pos,ticks=len(frames),winners=int(loop.last_mesh_winner_count),score_span=float(score.max()-score.min()) if score is not None and score.numel() else 0.,selected=int(ids[int(score.argmax())]) if score is not None and score.numel() else None))
        return ret
    setattr(core,names[0],prepare);setattr(core,names[1],token)
    try:yield
    finally:
        for n,(had,p) in prior.items():
            if had:setattr(core,n,p)
            else:delattr(core,n)
        for row,b,r in sessions:
            row['branch']=w3.reduce_branch(b,row['prompt'],row['semantic']);row['resonance']=r.audit;records.append(row)


def emit(fp,row):
    if row['stage']=='start':row['stage2']={k:SESSION[k] for k in ('fit_count','fit_classes','source_count','version')};row['runner_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
    ORIGINAL_EMIT(fp,row)
    print(row['seed'],row.get('mode',''),row['stage'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--max-seconds',type=float,default=800.);a=p.parse_args()
    w3.make_inputs=setup;w3.route_context=route_context;w3.emit=emit
    # Actual pin recomputed against the reviewed source before initial run;
    # original runner checks this pin independently upon every seed.
    w3.RUNTIME=runtime_package_sha256(ROOT)
    with a.out.open('x',encoding='utf-8') as fp:
        for seed in a.seeds:w3.run(seed,'cpu',ROOT,fp,a.modes,1,a.max_seconds)

if __name__=='__main__':main()
