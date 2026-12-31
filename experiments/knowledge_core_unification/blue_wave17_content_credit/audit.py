"""Read-only actual native teacher/free traces. No target passed to free generation.

Use the exact published profile/harness. Observe the already issued full-vocab
prediction receipt immediately before the legal native learn call; capture the
actual read vector, scores/ranks, target and EOS columns before and after each
update. Observe free logits, same read, and score contributions. Teacher/read
factorials are later mathematical analyses, not installed weights.
"""
import argparse,contextlib,json,math
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS
from ..blue_wave17_native_policy import native_profiles
from ..blue_wave17_hypergraph.native_candidate import ANSWER

def vector(x):return x.detach().float().cpu().contiguous().numpy().astype('<f4',copy=False)
def pin(x):return sha256(vector(x).tobytes()).hexdigest()
def score(logits,ids,probe):
    z=vector(logits);cols={t:i for i,t in enumerate(ids)}
    if len(z)!=len(ids) or not np.isfinite(z).all():raise RuntimeError('invalid native full score')
    maximum=float(z.max());rows={str(t):dict(score=float(z[cols[t]]),rank=1+int(np.count_nonzero(z>z[cols[t]])),ties=int(np.count_nonzero(z==z[cols[t]])),margin=float(z[cols[t]]-maximum))for t in probe}
    return dict(vocab=len(ids),sha=sha256(z.tobytes()).hexdigest(),winner=int(ids[int(z.argmax())]),probe=rows)

def cols(loop,ids):return vector(loop.w_projector[:,[loop.token_to_col[t]for t in ids]]).T.copy()

@contextlib.contextmanager
def observing(path):
    train=Flat.train_wave_with_neuromodulator_reward;learn=SpikingLanguageLoop.learn;gen=Flat.pure_neural_generate_response;dist=Flat._language_token_distribution
    stack=[];arm=-1;calls=0;last_arm=-1;current_core=None
    with path.open('w') as stream:
        def emit(d):stream.write(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');stream.flush()
        def ids(core):
            v=tuple(core.encode_text(w)[0]for w in ANSWER);assert all(len(core.encode_text(w))==1 for w in ANSWER);return (*v,core.eos_token_id)
        @wraps(train)
        def tr(self,pairs,wave_idx=1,*args,**kwargs):
            nonlocal current_core,last_arm
            current_core=self
            # wave1 marks arm; pristine/post free grouping inferred offline
            if wave_idx==1:last_arm+=1
            stack.append(('teacher',last_arm,wave_idx));emit(dict(kind='train_begin',arm=last_arm,wave=wave_idx,pairs=[dict(stimulus=p.stimulus_ids,response=p.response_ids)for p in pairs],probe_tokens=ids(self)))
            try:return train(self,pairs,wave_idx,*args,**kwargs)
            finally:stack.pop();emit(dict(kind='train_end',arm=last_arm,wave=wave_idx))
        @wraps(learn)
        def le(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            if not stack or stack[-1][0]!='teacher' or current_core is None or self is not current_core.spiking_language_loop:return learn(self,cortical_out,target_token,token_ids,task_modulation,modulators)
            receipt=_PREDICTIONS.get(self);assert receipt is not None and receipt[0] is cortical_out
            probe=ids(current_core);before=cols(self,probe);read=vector(self.decoder_input(self.last_features)).copy();scores=score(receipt[2],self.token_ids,probe)
            onset=bool(cortical_out.language_onset);event=bool(self.last_spike_nonzero);ticks=[int(f.tick_id)for f in cortical_out.zone_event_frames]
            # Score closure checks actual selected columns to FP32 tolerance.
            compare=before@read;actual=np.array([scores['probe'][str(t)]['score']for t in probe]);closure=float(np.max(abs(compare-actual)))
            result=learn(self,cortical_out,target_token,token_ids,task_modulation,modulators);after=cols(self,probe)
            emit(dict(kind='teacher',arm=stack[-1][1],wave=stack[-1][2],target=int(target_token),onset=onset,eventful=event,ticks=ticks,score=scores,read=read.tolist(),w_before=before.tolist(),w_after=after.tolist(),closure=closure,update={k:v for k,v in result.items()if isinstance(v,(bool,int,float,str)) or v is None}));return result
        @wraps(gen)
        def ge(self,user_utterance,*args,**kwargs):
            nonlocal current_core
            current_core=self;stack.append(('free',user_utterance));emit(dict(kind='free_begin',prompt=user_utterance))
            try:return gen(self,user_utterance,*args,**kwargs)
            finally:stack.pop();emit(dict(kind='free_end',prompt=user_utterance))
        @wraps(dist)
        def di(self,q_vec,prefix,pos,*args,**kwargs):
            result=dist(self,q_vec,prefix,pos,*args,**kwargs)
            if stack and stack[-1][0]=='free':
                tokens,logits,out,l5=result;loop=self.spiking_language_loop;probe=ids(self);read=vector(loop.decoder_input(loop.last_features)).copy();w=cols(loop,probe);s=score(logits,tokens,probe);closure=float(np.max(abs(w@read-np.array([s['probe'][str(t)]['score']for t in probe]))))
                emit(dict(kind='free',prompt=stack[-1][1],pos=int(pos),prefix=list(prefix),eventful=bool(loop.last_spike_nonzero),ticks=[int(f.tick_id)for f in out.zone_event_frames],q=vector(q_vec).tolist(),score=s,read=read.tolist(),w=w.tolist(),closure=closure))
            return result
        Flat.train_wave_with_neuromodulator_reward=tr;SpikingLanguageLoop.learn=le;Flat.pure_neural_generate_response=ge;Flat._language_token_distribution=di
        try:yield
        finally:Flat.train_wave_with_neuromodulator_reward=train;SpikingLanguageLoop.learn=learn;Flat.pure_neural_generate_response=gen;Flat._language_token_distribution=dist

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--profile',choices=native_profiles.PROFILES,required=True);p.add_argument('--arms',nargs='+',choices=native_profiles.ARMS,default=('stock',));a=p.parse_args()
 with observing(a.audit):native_profiles.run(a.seed,a.assets,a.out,tuple(a.arms),3,profile=a.profile)
