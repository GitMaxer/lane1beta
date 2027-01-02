"""Full-vocabulary Coincidence SLL transport, not trained-owner qualification."""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,json,lzma,random
from contextlib import nullcontext
import numpy as np
import torch

from physical_window import observe_window,local_method,physical_frame,bits
from run_native import pack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe

ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCES=(('Alice',' carries',' garden'),('Boris',' follows',' office'))
PROMPTS=('Alice carries a parcel in the garden.','Boris follows a visitor in the office.')
LABELS=('gold circle','silver square')

def run(root,seed,raw_output,balanced=False):
    for n,h in ASSETS.items():
        if hashlib.sha256((root/'data/gpt2'/n).read_bytes()).hexdigest()!=h:raise RuntimeError('tokenizer pin')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    q=Flat(root,workers=1,cpu_threads=1,seed=seed,
           integration_config=IntegrationConfig(language_full_window=True,ticks_per_token=4),
           cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        loop=q.spiking_language_loop
        loop.ensure_tokens(list(range(50257)))
        if loop.token_ids!=list(range(50257)):raise RuntimeError('full vocabulary missing')
        q.configure_online_learning(enabled=False)
        bank=NativeKnowledgeCore(2,Layout(width=512),seed=seed)
        hs=[]
        for parts in SOURCES:
            off=0;fields=[]
            for literal,n in zip(parts,bank.layout.roles,strict=True):
                v=torch.stack([q.get_vec64(t) for t in q.encode_text(literal)]).mean(0).detach().cpu().numpy()
                fields.append(v[off:off+n]);off+=n
            hs.append(HarmonicCode.from_fields(bank.layout,fields))
        # Two actual teaching observations only, not a prequalification campaign.
        # Prompt/literal geometry is independent of the teacher labels.
        for prompt,label in zip(PROMPTS,LABELS,strict=True):
            if set(q.encode_text(prompt))&set(q.encode_text(label)):raise RuntimeError('teacher token leak')
            for tok in q.encode_text(prompt)+q.encode_text(label):q.get_vec64(tok)
        train_start=int(q.chemistry.tick);acq=[]
        for i,(prompt,label,h) in enumerate(zip(PROMPTS,LABELS,hs,strict=True)):
            pair=TokenizedDialogPair('blue-wave-transport',q.encode_text(prompt),q.encode_text(label))
            with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
                stats=q.train_wave_with_neuromodulator_reward([pair],wave_idx=i+1,
                        training_modules=('spiking','hippocampus','dendritic','onset'))
            acq.append(s.learn_observed(h.fingerprint) if stats.get('spiking_token_updates',0)>0 else 'native_no_update')
        training=int(q.chemistry.tick)-train_start
        q.life.cfg.ticks_per_token=8
        bank_sha=bank.fingerprint();cases=[];rawcases=[]
        for i,(prompt,label,h) in enumerate(zip(PROMPTS,LABELS,hs,strict=True)):
            pair=GenerationCase(f'wave-{i}','source_transport',prompt,(label,))
            pre=capture_native_checkpoint(q);arms={};rawarms={}
            for arm in (('stock','observe','balanced_relative','balanced_permuted','reverse_order') if balanced else ('stock','observe','relative','permuted_amplitude','reverse_order')):
                captures=[];predictions=[];orig=loop.predict
                def predict(out,token_ids,*a,**kw):
                    frames=tuple(map(physical_frame,out.zone_event_frames))
                    logits=orig(out,token_ids,*a,**kw)
                    if list(token_ids)!=list(range(50257)) or logits.numel()!=50257:raise RuntimeError('vocab truncated')
                    predictions.append(dict(frames=frames,score=bits(logits),features=bits(loop.last_features),
                                            event=bool(loop.last_spike_nonzero),vocab_count=len(token_ids)))
                    return logits
                with q.native_knowledge_session(bank,h,mode='CB',budget=2) as s:
                    with local_method(loop,'predict',predict):
                        with observe_window(q,arm,captures) if arm!='stock' else nullcontext():
                            result=run_native_generation_probe(q,[pair],max_tokens=2,max_physical_ticks=1000,max_seconds=180.,
                                                                mesh_recovery_extra_windows=0,release_adaptation=False)
                if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=bank_sha:raise RuntimeError('rollback leak')
                if s.ambiguous or len(s.windows)!=len(predictions):raise RuntimeError('multiple finish/decode')
                if arm!='stock':
                    if len(captures)!=len(predictions):raise RuntimeError('capture/window count')
                    for j,((first,last,onsets,prior),pred,w) in enumerate(zip(captures,predictions,s.windows,strict=True)):
                        if last.frames!=pred['frames'] or prior!=j or w['position']!=last.position or w['ticks']!=len(last.frames):
                            raise RuntimeError('physical frames changed before decoder')
                        # Coincidence SLL captures exact post-column input. Join
                        # the real delivered tensor to its same physical zone/tick.
                        for d in last.deliveries:
                            f=last.frames[d.tick-last.start-1]
                            if f.actual_afferents is None:raise RuntimeError('Coincidence afferent missing')
                            a=np.frombuffer(f.actual_afferents.data,dtype=np.float32).reshape(f.actual_afferents.shape)
                            if a[d.zone].tobytes()!=d.afferent.data:raise RuntimeError('basal afferent not physically consumed')
                row=result['rows'][0]
                arms[arm]=dict(eval=result,predictions=[dict(frames=pack(p['frames']),score=p['score'].sha,
                    features=p['features'].sha,event=p['event'],vocab_count=p['vocab_count']) for p in predictions],
                    windows=s.windows,captures=[{'first':pack(f),'final':pack(l),'token_events':o,'prior_windows':n,
                                    'final_payload_bytes':l.payload_bytes} for f,l,o,n in captures],rollback=True,
                    physical_ticks=result['physical_ticks'])
                rawarms[arm]={'captures':[{'first':pack(f,True),'final':pack(l,True)} for f,l,_,_ in captures]}
            a,b=arms['stock'],arms['observe']
            for field in ('predictions','windows','physical_ticks'):
                if a[field]!=b[field]:raise RuntimeError('full-vocab exact callback parity failed '+field)
            # Scores and actual raw native decisions must match; omit elapsed data.
            for field in ('raw_decisions','content_exact','completed_correct','learned_eos','immediate_eos'):
                if a['eval']['rows'][0].get(field)!=b['eval']['rows'][0].get(field):raise RuntimeError('full-vocab decoded outcome differs '+field)
            for arm in set(arms)-{'stock','observe'}:
                if arms[arm]['captures'][0]['first']!=arms['observe']['captures'][0]['first']:
                    raise RuntimeError('changed first wave before action')
            cases.append(dict(key=i,arms=arms,exact_noop=True));rawcases.append(dict(key=i,arms=rawarms))
        raw_output.write_bytes(lzma.compress(json.dumps(rawcases,separators=(',',':'),allow_nan=False).encode()))
        return dict(seed=seed,width=512,baseline='5ea4a3a269727281ff765782e7d5ad7544fd349d',
            native_tree='f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3',torch=torch.__version__,cuda=torch.cuda.is_available(),
            registered_vocab=50257,architecture=loop.architecture_id,train_ticks=training,acquisition=acq,page_count=len(bank.pages),
            physical_ticks=training+sum(a['physical_ticks'] for c in cases for a in c['arms'].values()),cases=cases,
            qualification='native full vocabulary transport only; no prequalified receiver')
    finally:q.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--balanced',action='store_true');a=p.parse_args()
    a.output.write_text(json.dumps(run(a.root,a.seed,a.raw,a.balanced),indent=2,allow_nan=False))
