"""Wave19A — actual contextual polysemy with source-acquired HKB law.
Same visible entity+marker pair appears in three observed contexts, each
with a different relation. Dynamic literal BPE compiler is trained only on
source witnesses. No exact prompt map; no target or correct native bank row
fed to the decoder. Ordinary native source-bound phase training, then frozen
read-only controls for actual source-compatible row, nearest, wrong posterior,
wrong actual context and no source. Candidate only, no production changes.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,scoped as source_scope,req,data_sha256,
    GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from ..blue_wave18_ca3_source_gate.native_dynamic import codec
from ..blue_wave18_ca3_source_gate.gate import qualify
from ..blue_wave18_ca3_source_gate.native_retrieval import make_scope
from .fixture import design,CONTEXTS,WORD_A,WORD_B
from .compiler import learn as explicit_learn,Codes as ExplicitCodes
from .learned_lexicon import learn,LearnedCodes

SEEDS=(11303,11311)
NEW_FORMS=('The marker {b} lies beside module {a} in chamber {c}. Report the badge.',
           'Which badge describes marker {b} on module {a} in chamber {c}?')

class Authority:
    def __init__(self,source):self.source=source;self.source_digest=source.model.source_pin
    def current(self,owner):return self.source.model.current(owner)
class Posterior:
    def __init__(self,codes):self.codes=codes
    def __contains__(self,p):return p in self.codes
    def __getitem__(self,p):
        r=self.codes.visible(p);req(r is not None,'current observed source cue')
        return self.codes.source.posterior(r[0]).tolist()

def construct(seed,assets):
    rows,source,basis,prov=design(seed);enc,dec=codec(assets)
    # Learn from only source-observed TRAIN lexical bindings, not teacher IDs.
    observed=tuple((r['key'],r['prompt'],tuple(r['visible']))for r in rows if r['split']=='train')
    compiler=learn(observed,enc,dec,source.model.source_pin);codes=LearnedCodes(source,compiler,enc,dec,basis);wrong=LearnedCodes(source,compiler,enc,dec,basis,rotation=1)
    explicit=ExplicitCodes(source,explicit_learn(observed,enc,dec,source.model.source_pin),enc,dec,basis)
    original={r['prompt']for r in rows if r['split']=='train'}
    for r in rows:
        if r['split']!='train':
            x,y,c=r['visible'];i=int(r['key'].split('-')[-1]);r['prompt']=NEW_FORMS[i].format(a=WORD_A[x],b=WORD_B[y],c=CONTEXTS[c])
        req(codes.visible(r['prompt'])[0]==explicit.visible(r['prompt'])[0]==tuple(r['visible']),'learned source compiler and explicit control roundtrip')
    req(all(r['prompt']not in original for r in rows if r['split']!='train'),'unseen lexical forms not in FIT')
    for t in ('chamber north module amber marker triangle chamber east','chamber west module amber marker circle','chamber north module circle marker amber'):
        req(t not in codes,'unknown/ambiguous source refused')
    prov=dict(prov,compiler_digest=compiler.digest(),bindings=[vars(x)for x in compiler.bindings],compiler_fit_sources=[i for i,_,_ in observed],native_source_prompt_table=False,induced_role_markers=True,explicit_compiler_parity=54,new_forms=NEW_FORMS)
    return rows,codes,wrong,prov,source

def run(seed,assets,out):
    req(seed in SEEDS,'predeclared bounded contextual native seed');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,codes,wrong,prov,source=construct(seed,assets);cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,cases=rows,source=prov,arms={},candidate_only=True,scope='dynamic_context_source_explicit_literal_grammar_not_autonomous_semantic_discovery')
    started=time.monotonic()
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);snap=core.export_runtime_state();pin=data_sha256(snap);result['pristine']=pin
        for r in rows:
            t=core.encode_text(r['answer']);q=core.encode_text(r['prompt']);req(len(t)==1 and t[0]not in q and q==codes.enc(r['prompt']),'hidden teacher and exact current native BPE')
        req(len({tuple(core.encode_text(r['prompt']))for r in rows})==54,'distinct actual native source IDs')
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows];training=[r for r in rows if r['split']=='train'];req(len(training)==18,'18 source-observed training cues')
        phase=[];records=[];weights=[]
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,codes,'bound',None,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                records.clear();tick=int(core.chemistry.tick)
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500)
                    schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue19-observed-context-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                    result.update(status='training',pre=pre,train_ticks=int(core.chemistry.tick)-tick,weights=weights,train_records=records);save()
            authority=Authority(source);posterior=Posterior(codes);w=qualify(tuple(r['prompt']for r in training),posterior,records,authority.source_digest)
            trained=data_sha256(core.export_runtime_state());result.update(trained_pin=trained,witnesses={i:vars(v)for i,v in w.items()});save()
            # Capture only actual final physical row copies; ambiguous and
            # unqualified rows are retained as refusals, not forced.
            scope=make_scope();preflight=[]
            with scope(core,codes,posterior,authority,source.owner,w,'baseline',preflight):
                for r in rows:
                    with core.evaluation_context():core.compute_clause_attractor_poles(r['prompt'])
            result.update(final_preflight=preflight);save()
            for mode in ('baseline','qualified','nearest','derange1','wrong_context','stock_no_source'):
                rec=[]
                if mode in ('wrong_context','stock_no_source'):
                    cm=source_scope(core,wrong if mode=='wrong_context'else codes,'bound'if mode=='wrong_context'else'stock',None,rec)
                else:
                    # Non-None sentinel designates evaluation after final preflight.
                    # This retrieval policy does not use a Gram rotation.
                    cm=scope(core,codes,posterior,authority,source.owner,w,mode,rec,np.eye(64))
                with cm:post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==trained,'exact frozen owner after native evaluation')
                result['arms'][mode]=dict(post=post,transport=rec);result.update(status='evaluation',phase_records=phase);save()
        result.update(status='complete',total_actual_ticks=result['train_ticks']+pre['physical_ticks']+sum(a['post']['physical_ticks']for a in result['arms'].values()),wall_seconds=time.monotonic()-started,
                      observed_dynamic_compiler_receipts=codes.receipts,wrong_context_compiler_receipts=wrong.receipts);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
