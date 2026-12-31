import argparse,json,random,functools
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
def h(x):
    if hasattr(x,'detach'):x=x.detach().float().cpu().contiguous().numpy()
    return sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()
def sh(x):return sha256(str(x).encode()).hexdigest()
def run(core,seed,torch,checkpoint):
    obj=torch.load(checkpoint,map_location='cpu',weights_only=False);assert obj['seed']==seed
    core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random'])
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    pin=digest();assert pin==obj['pin'];base=obj['state'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
    def rngpin():
        n=np.random.get_state();return sha256(torch.random.get_rng_state().numpy().tobytes()+n[1].tobytes()+repr((n[0],n[2:],random.getstate())).encode()).hexdigest()
    rp=rngpin()
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin and rngpin()==rp
    train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2]
    allrows=[(name,p,t) for name,group in [('old',OLD),('oldheld',OLD_HELD),('new',train),('newheld',held)] for p,t in group]
    cls=type(core);dcls=type(core.dendritic_plateau_readout);rcls=type(core.role_filler_binder);clean0=dcls.clean_up_stimulus_in_ca3_attractor;rewrite0=rcls.rewrite_utterance_to_canonical_for_ca3;content0=cls.clause_content_ids;pole0=cls.compute_clause_attractor_poles;prep0=cls._prepare_language_query;dist0=cls._language_token_distribution;ctx0=cls.evaluation_context
    trace=[];records=[];mode='native';cache=None;active=False;ticks=0
    @functools.wraps(rewrite0)
    def rewrite(self,*args,**kw):
        r=rewrite0(self,*args,**kw)
        if self is core.role_filler_binder and active:trace.append(dict(stage='canonical_rewrite',text=r,sha=sh(r)))
        return r
    def content(self,ids):
        r=content0(self,ids)
        if self is core and active:trace.append(dict(stage='clause_content',ids=list(map(int,ids)),selected=list(map(int,r)),words=[self.decode_token(i) for i in r]))
        return r
    @functools.wraps(clean0)
    def clean(self,x,*args,**kw):
        r=clean0(self,x,*args,**kw)
        if self is core.dendritic_plateau_readout and active:
            v,info=r;sdr=kw.get('q_sdr2048');trace.append(dict(stage='ca3_cleanup',input=h(x),output=h(v),sdr=h(sdr) if sdr is not None else None,resonance=float(info[0][0]) if info else None,cos=float(torch.nn.functional.cosine_similarity(x.reshape(-1),v.reshape(-1),dim=0))))
        return r
    def poles(self,*args,**kw):
        r=pole0(self,*args,**kw)
        if self is core and active:trace.append(dict(stage='poles',count=len(r),hashes=[h(x) for x in r],indices=list(map(int,self.last_selected_ca3_pole_indices)),res=[float(x) for x in self.last_selected_ca3_pole_resonances]))
        return r
    def prep(self,prompt,q,*args,**kw):
        if self is core:kw['query_preparation_mode']=mode
        r=prep0(self,prompt,q,*args,**kw)
        if self is core and active:trace.append(dict(stage='prepared',raw=h(q),chosen=h(r[0]),poles=[h(x) for x in r[1]],mode=mode))
        return r
    def dist(self,q,prefix,pos,*args,**kw):
        r=dist0(self,q,prefix,pos,*args,**kw)
        if self is core and active:
            ids,logits,out,l5=r;loop=core.spiking_language_loop;f=tuple(out.zone_event_frames);trace.append(dict(stage='decoder_query',pos=int(pos),q=h(q),event=bool(loop.last_spike_nonzero),feature=h(loop.last_features),logits=h(logits),top=int(ids[int(logits.argmax())]),ticks=[int(x.tick_id) for x in f],raster=[h(x.spikes_by_zone) for x in f]))
        return r
    def ctx(self,*args,**kw):
        if self is core:kw['external_backup_cache']=cache;kw['strict_content']=True
        return ctx0(self,*args,**kw)
    rcls.rewrite_utterance_to_canonical_for_ca3=rewrite;cls.clause_content_ids=content;dcls.clean_up_stimulus_in_ca3_attractor=clean;cls.compute_clause_attractor_poles=poles;cls._prepare_language_query=prep;cls._language_token_distribution=dist
    try:
        for mode in ('native','consistent','angle_control'):
            cache=None
            try:
                for name,p,t in allrows:
                    restore();trace.clear();active=True
                    teacher=core.teacher_forced_likelihood(p,t,native_trace_diagnostics=True);tt=teacher.get('measured_physical_ticks',0);ticks+=tt;teachtrace=list(trace);trace.clear();restore()
                    # Free native output for old retention, not new untrained labels.
                    start=int(core.chemistry.tick)
                    with core.evaluation_context():
                        f=core.pure_neural_generate_response(p,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False,query_preparation_mode=mode);nt=int(core.chemistry.tick)-start
                    ticks+=nt;active=False;restore();ids=f.get('selected_surface_token_ids',[]);eos=bool(f.get('stopped_by_learned_eos'));rec=dict(mode=mode,group=name,source=sh(p),target=core.encode_text(t),teacher_ticks=tt,free_ticks=nt,teacher_trace=teachtrace,free_trace=list(trace),free_ids=ids,free_eos=eos,correct=ids==core.encode_text(t) and eos,finish=f.get('generation_finish_reason'));records.append(rec);print(seed,mode,name,rec['correct'],flush=True)
            finally:cache=None;active=False
    finally:
        rcls.rewrite_utterance_to_canonical_for_ca3=rewrite0;cls.clause_content_ids=content0;dcls.clean_up_stimulus_in_ca3_attractor=clean0;cls.compute_clause_attractor_poles=pole0;cls._prepare_language_query=prep0;cls._language_token_distribution=dist0
    restore()
    # Matched across temperature pairs; group names and target semantic IDs only
    # used in posthoc comparisons, never in the native query route.
    old_prev=Path('/tmp/p258-11867.json');prev={}
    if old_prev.exists():prev={r['source']:r['value_hashes']['query'] for r in json.loads(old_prev.read_text())['seeds'][str(seed)]['rows'] if r['pos']==0}
    def onset(rec):return next(r for r in rec['teacher_trace'] if r['stage']=='decoder_query' and r['pos']==0)
    def pstage(rec,stage):return [r for r in rec['teacher_trace'] if r['stage']==stage]
    summary={}
    for mode in ('native','consistent','angle_control'):
        rr=[r for r in records if r['mode']==mode];new=[r for r in rr if r['group'] in ('new','newheld')]
        if mode=='native' and prev:assert all(onset(r)['q']==prev[r['source']] for r in rr)
        summary[mode]=dict(query_unique=len(set(onset(r)['q'] for r in new)),actual_feature_unique=len(set(onset(r)['feature'] for r in new)),actual_eventful=sum(onset(r)['event'] for r in new),old_correct=sum(r['correct'] for r in rr if r['group'] in ('old','oldheld')),poles_counts=[len(pstage(r,'poles')[0]['hashes']) for r in new],native_selected_indices=[pstage(r,'poles')[0]['indices'] for r in new])
    return dict(seed=seed,pin=pin,physical_ticks=ticks,summary=summary,rows=records)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--local-checkpoint',type=Path,required=True);a=p.parse_args()
    for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch,a.local_checkpoint);a.out.write_text(json.dumps(dict(scope='P261_query_collapse_trace',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
