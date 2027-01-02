"""New actual Flat physical-window transport experiment, no language claim."""
from __future__ import annotations
from pathlib import Path
from dataclasses import fields,is_dataclass
from contextlib import nullcontext
import argparse,base64,json,lzma,random
import numpy as np
import torch

from physical_window import observe_window,local_method,physical_frame,bits,Bits
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

def pack(x,raw=False):
    if isinstance(x,Bits):
        r={'dtype':x.dtype,'shape':x.shape,'sha':x.sha,'bytes':len(x.data)}
        if raw:r['b64']=base64.b64encode(x.data).decode()
        return r
    if is_dataclass(x):
        return {f.name:pack(getattr(x,f.name),raw) for f in fields(x) if f.name!='owner'}
    if isinstance(x,(tuple,list)):return [pack(v,raw) for v in x]
    if isinstance(x,dict):return {k:pack(v,raw) for k,v in x.items()}
    return x

def run(root,seed,width,raw_output,extended=False):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}))
    (root/'merges.txt').write_text('#version: 0.2\n')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    q=fixture.owner(seed,root)
    q.ba44_syntax_enabled=True;q.ba44_syntax_gain=float(q.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
    q.life.cfg.ticks_per_token=4;q.life.cfg.language_full_window=True
    bank=NativeKnowledgeCore(2,Layout(width=width))
    rng=np.random.default_rng(seed+42)
    sources={k:HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles])
             for k in baseline.A_TRAIN+baseline.A_HELD}
    mapping=(6,7);training=[];acquired=[]
    for i,k in enumerate(baseline.A_TRAIN*3):
        h=sources[k]
        with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
            lesson=baseline._train_lesson(q,None,'stock',k,mapping,i+1,'A')
        acquired.append(s.learn_observed(h.fingerprint) if lesson['updates'] else 'native_no_update')
        training.append(lesson['ticks'])
    q.life.cfg.ticks_per_token=8
    # The single physical present has a fixed 8-tick window. Allocation is
    # forced to its full configured minimum by native language_full_window.
    bsha=bank.fingerprint();cases=[];raw_cases=[]
    for key in baseline.A_TRAIN+baseline.A_HELD:
        pre=capture_native_checkpoint(q);arms={};raw_arms={}
        for arm in (('stock','observe','unread_first','repeat_prefix','reverse_order') if extended else ('stock','observe','relative','permuted_amplitude','reverse_order')):
            captures=[];predictions=[]
            loop=q.spiking_language_loop;orig=loop.predict
            def predict(out,token_ids,*a,**kw):
                frames=tuple(map(physical_frame,out.zone_event_frames))
                scores=orig(out,token_ids,*a,**kw)
                predictions.append({'frames':frames,'score':bits(scores),'features':bits(loop.last_features),
                    'vocab':list(map(int,token_ids)),'event':bool(loop.last_spike_nonzero)})
                return scores
            with q.native_knowledge_session(bank,sources[key],mode='CB',budget=2) as s:
                with local_method(loop,'predict',predict):
                    with observe_window(q,arm,captures) if arm!='stock' else nullcontext():
                        out=baseline._run_free(q,None,'stock',key,mapping)
            if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=bsha:raise RuntimeError('rollback leak')
            if s.ambiguous or len(s.windows)!=len(predictions):raise RuntimeError('one decode/finish per token violated')
            if arm!='stock':
                if len(captures)!=len(predictions):raise RuntimeError('one window per decode')
                for i,((first,last,onsets,prior),p,w) in enumerate(zip(captures,predictions,s.windows,strict=True)):
                    if last.frames!=p['frames'] or prior!=i or w['position']!=last.position or w['ticks']!=len(last.frames):
                        raise RuntimeError('actual frame transport broken')
                    if len(last.deliveries)!=len(w['deliveries']):raise RuntimeError('delivery ledger cardinality')
                    for d,l in zip(last.deliveries,w['deliveries'],strict=True):
                        if (d.tick,d.zone,d.record,d.kind,d.tile,d.requested_dose)!=(l['tick'],l['zone'],l['record'],l['kind'],l['tile'],l['dose']):
                            raise RuntimeError('delivery ledger disagrees with native port')
                        if d.requested_dose>.101*d.base_norm+1e-8:raise RuntimeError('cap exceeded')
            pred_summary=[{'frames':pack(p['frames']),'score':p['score'].sha,'features':p['features'].sha,
                           'vocab':p['vocab'],'event':p['event']} for p in predictions]
            a={k:out[k] for k in ('tokens','natural_eos','exact','finish_reason','ticks','ca3_query','rollback')}
            a.update(predictions=pred_summary,windows=s.windows,
                     captures=[{'first':pack(f),'final':pack(l),'token_events':onsets,'prior_windows':n,
                                'first_payload_bytes':f.payload_bytes,'final_payload_bytes':l.payload_bytes}
                               for f,l,onsets,n in captures])
            # Full byte evidence remains separate from aggregate receipts.
            raw_arms[arm]={'captures':[{'first':pack(f,True),'final':pack(l,True)} for f,l,_,_ in captures]}
            arms[arm]=a
        a,b=arms['stock'],arms['observe']
        if any(a[k]!=b[k] for k in ('tokens','natural_eos','exact','finish_reason','ticks','ca3_query','predictions','windows')):
            raise RuntimeError('callback-on no-op fails exact parity')
        # All first wave prefixes must be exact for first token, irrespective
        # of later generated history. Subsequent divergence is deliberately
        # retained, not filtered through matched-dose acceptance.
        prefix=arms['observe']['captures'][0]['first']
        for arm in set(arms)-{'stock','observe'}:
            if arms[arm]['captures'][0]['first']!=prefix:raise RuntimeError('first wave differs before action')
        raw_cases.append({'key':key,'arms':raw_arms})
        cases.append({'key':key,'arms':arms,'exact_noop':True})
    raw_output.write_bytes(lzma.compress(json.dumps(raw_cases,separators=(',',':'),allow_nan=False).encode()))
    return dict(seed=seed,width=width,baseline='5ea4a3a269727281ff765782e7d5ad7544fd349d',
                native_tree='f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3',torch=torch.__version__,cuda=torch.cuda.is_available(),
                registered_vocab=9,acquisition=acquired,page_count=len(bank.pages),train_ticks=sum(training),
                physical_ticks=sum(training)+sum(a['ticks'] for c in cases for a in c['arms'].values()),cases=cases,
                qualification='fixed single live Window, real native tick/frame and afferent transport; no semantic gain claim')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--seed',type=int,required=True)
    p.add_argument('--width',type=int,choices=(256,512),required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--extended',action='store_true');args=p.parse_args()
    args.output.write_text(json.dumps(run(args.root,args.seed,args.width,args.raw,args.extended),indent=2,allow_nan=False))
