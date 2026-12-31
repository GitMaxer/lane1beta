"""Read-only native evaluation with exact verification and no outer full snapshot.
P233 validates the same semantics in two actual owners; this is a harness only.
"""
import random
from hashlib import sha256
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache

def test_rows(core,rows,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def rngpin():
        n=np.random.get_state();return (sha256(repr(random.getstate()).encode()).hexdigest(),sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
    cls=type(core);orig=cls.evaluation_context;pin=digest();rp=rngpin();out=[];cache=ExternalEvaluationBackupCache()
    def ctx(self,*args,**kw):
        if self is core:
            assert not kw.get('external_backup_cache');kw['external_backup_cache']=cache;kw['strict_content']=True
        return orig(self,*args,**kw)
    cls.evaluation_context=ctx
    try:
        for prompt,target in rows:
            assert digest()==pin and rngpin()==rp
            teacher=core.teacher_forced_likelihood(prompt,target,native_trace_diagnostics=True)
            if teacher.get('available'):
                t=teacher['token_rank_trace'][0];term=teacher.get('termination',{});teach=dict(event=t['mesh_event_available'],target_rank=t['target_rank_in_evaluated_distribution'],candidate_count=t['candidate_count'],top1=t['correct_top1'],eos=term.get('correct'),physical_ticks=teacher.get('measured_physical_ticks',0))
            else:teach=dict(available=False,reason=teacher.get('reason'),physical_ticks=0)
            assert digest()==pin and rngpin()==rp;start=int(core.chemistry.tick)
            with core.evaluation_context():
                resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);nt=int(core.chemistry.tick)-start
            assert digest()==pin and rngpin()==rp;exp=core.encode_text(target);actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));out.append(dict(source=sha256(prompt.encode()).hexdigest(),target=exp,teacher=teach,free_ids=actual,free_eos=eos,free_correct=actual==exp and eos,finish=resp.get('generation_finish_reason'),free_physical_ticks=nt))
    finally:cls.evaluation_context=orig;cache.close()
    return out
