"""Wave21C — actual M0/M1/M2 source-revision sensitivity at one frozen native W.

Train same 27 observed canonical cues and three classes on M0 only. Native
query prompts never change through revisions. Source M1 rotates observed
relation in context0; M2 restores that relation via two further revisions and
new source pins. Full reference carrier vs class-only source comparator; the
latter is a strong simple typed read, not an external answer token generator.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave17_hypergraph.hypergraph import observations
from .fixture import Source,source_fixture
from .native_context import construct
from .native_reserve_growth import SourceIndex
from .learned_lexicon import learn
from .wave21_revision import revise_context
from .context_reference_lease import compile,advance,encode,ALL
from .reference_lens import project,unproject

SEEDS=(11353,11359)
LABELS={11353:(("orchid","scarlet","cobalt"),("cross","star","diamond"),("gold","silver","stone")),11359:(("cedar","maple","birch"),("ring","line","point"),("glass","metal","wood"))}

def prepare(seed,assets):
    from . import fixture,native_context
    a,b,w=LABELS[seed];fixture.WORD_A=a;fixture.WORD_B=b;fixture.ANSWER=w;native_context.WORD_A=a;native_context.WORD_B=b
    rows,codes,_,prov,s0=construct(seed,assets);M0,C,U0,H=source_fixture(seed+17000);req(M0.digest()==s0.owner.digest(),'canonical M0 replica');G=tuple(c[2]for c in C)
    lexical=tuple((r['key'],r['prompt'],tuple(r['visible']))for r in rows if r['split']=='train');lease0=compile(s0,G,seed)
    M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());context_index={11353:1,11359:2}[seed];offset={11353:0,11359:1}[seed];ctx=s0.locations[context_index][1];from .wave22_local_source import revise;n1=revise(M1,ctx,s0.axes,offset);h1=revise(U1,ctx,s0.axes,offset)
    m,_=fit(M1,C,FACETS);s1=Source(M1,m['local_shared_theta'],s0.axes,s0.locations);lease1,a=advance(s0,s1,lease0,G)
    M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot());n2=h2=0
    for _ in range(2):n2+=revise(M2,ctx,s0.axes,offset);h2+=revise(U2,ctx,s0.axes,offset)
    m,_=fit(M2,C,FACETS);s2=Source(M2,m['local_shared_theta'],s0.axes,s0.locations);lease2,b=advance(s1,s2,lease1,G)
    stages=[];codebook=prov['codebook']
    for ss,U,lease in ((s0,U0,lease0),(s1,U1,lease1),(s2,U2,lease2)):
        truth={}
        for c,Q in enumerate(H):
            for r in observations(U,Q,FACETS,'validate'):
                x,y,z=(r.labels[FACETS.index(v)]for v in ss.axes);key=x,y,c;req(key not in truth or truth[key]==z,'independent held observed law');truth[key]=z
        req(len(truth)==27,'complete independent held source coverage')
        idx={};hard={};lens={};only={}
        for k in ALL:
            status,v=encode(ss,lease,k);req(status=='encoded','current reference lease carrier');idx[k]=v;lens[k]=project(ss,lease,v,beta=.7);only[k]=project(ss,lease,v,beta=1.);req(np.max(abs(unproject(ss,lease,lens[k],beta=.7)-v))<1e-8,'lossless lens inverse')
            p=np.asarray(ss.posterior(k));req(int(p.argmax())==truth[k],'qualified revised source prediction')
            raw=(np.eye(3)[int(p.argmax())]-1/3)@codes.basis;hard[k]=raw/np.linalg.norm(raw)
        # Literal labels are revalidated on the same independent lexical
        # observations; the revised relation target is never in the prompt.
        comp=learn(lexical,codes.enc,codes.dec,ss.model.source_pin)
        mk=lambda ix,mode:SourceIndex(ss,comp,codes.enc,codes.dec,codes.basis,index=ix,authority=lease,mode=mode)
        stages.append(dict(source=ss,lease=lease,truth=truth,full=mk(idx,'reference_lease'),hard=mk(hard,'class_only'),lens=mk(lens,'reference_lens'),relation_only=mk(only,'relation_only'),idx=idx,hard_idx=hard,lens_idx=lens,only_idx=only))
    old,mid,new=stages;req(all(np.array_equal(old['idx'][k],new['idx'][k])and np.array_equal(old['hard_idx'][k],new['hard_idx'][k])and np.array_equal(old['lens_idx'][k],new['lens_idx'][k])for k in ALL),'exact M2 carrier restoration')
    req(all(np.array_equal(old['idx'][k],mid['idx'][k])and np.array_equal(old['hard_idx'][k],mid['hard_idx'][k])and np.array_equal(old['lens_idx'][k],mid['lens_idx'][k])for k in ALL if k[2]!=context_index or k[1]!=(k[0]+offset)%3),'protected context current carrier parity')
    output=[]
    for r in rows:
        k=tuple(r['visible']);form=int(r['key'].rsplit('-',1)[1]);r=dict(r,split='train'if form==0 else 'newform',affected=k[2]==context_index and k[1]==(k[0]+offset)%3,expected=[codebook[s['truth'][k]]for s in stages]);r['answer']=r['expected'][0];output.append(r)
    return output,stages,dict(seed=seed,revised_context=context_index,tuple_offset=offset,literal_labels=LABELS[seed],owners=[s['source'].owner.digest()for s in stages],source_pins=[s['source'].model.source_pin for s in stages],leases=[s['lease'].digest()for s in stages],protected=24,affected=3,real_source_revisions=[n1,n2],independent_held_revisions=[h1,h2],lexical_compiler_fit=len(lexical),codebook=codebook,theta=a['theta_fixed']and b['theta_fixed'])

def run(seed,assets,out,mode,*,repair=False,repair_only=False):
    req(seed in SEEDS and mode in ('full','hard','lens','relation_only'),'predeclared bounded native revision');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,stages,prov=prepare(seed,assets);cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False);started=time.monotonic()
    result=dict(seed=seed,mode=mode,cases=rows,source=prov,arms={},candidate_only=True,scope='native_frozen_W_local_tuple_revision_new_literals_and_restoration',repair_requested=repair,repair_only=repair_only)
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);result['pristine']=data_sha256(core.export_runtime_state())
        training=[r for r in rows if r['split']=='train'];req(len(training)==27 and set(Counter(r['answer']for r in training).values())=={9},'balanced full source tuple coverage')
        for r in rows:
            q=core.encode_text(r['prompt']);req(all(len(core.encode_text(w))==1 and core.encode_text(w)[0]not in q for w in set(r['expected'])),'hidden actual BPE answers')
        # No pristine generation: native release disabled, fresh owner pin
        # recorded. Train on M0 only; identical lesson order and budget.
        phase=[];records=[];weights=[]
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,stages[0][mode],'bound',None,records):
                tick=int(core.chemistry.tick)
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500);schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue21-source-M0-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                    result.update(status='training',train_ticks=int(core.chemistry.tick)-tick,weights=weights,train_records=records);save();print('wave',wave+1,result['train_ticks'],flush=True)
            frozen=data_sha256(core.export_runtime_state());result['frozen_pin']=frozen;save()
            for i,stage in enumerate(stages):
                if repair_only and i==2:break # M2 rollback verified in prior exact owner run
                rec=[];cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['expected'][i],))for r in rows]
                with source_scope(core,stage[mode],'bound',None,rec):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==frozen,'identical full learned owner, W and chemistry after generation')
                result['arms'][f'M{i}']=dict(post=post,transport=rec);result.update(status='evaluation',phase_records=phase);save();print('M',i,'correct',post['completed_correct'],'EOS',post['learned_eos'],flush=True)
                if i==0:
                    learned={r['case_id'] for r in post['rows']if r['completed_correct']};targets={r['answer']for r in training if r['key']in learned};gate=(len(learned)>=36 and len(targets)==3);result['baseline_qualified']=gate;save()
                    if not gate:break
            if repair and result.get('baseline_qualified'):
                from .wave22_retrieval import acquire_bank,scoped as repair_scope
                w,bank,observed=acquire_bank(core,stages[0],training,records,carrier=mode);req(data_sha256(core.export_runtime_state())==frozen,'bank preflight frozen owner')
                result['repair_bank']=dict(witnesses={i:vars(v)for i,v in w.items()},bank=bank,actual=observed);result['repair_arms']={};save()
                if bank:
                    cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['expected'][1],))for r in rows]
                    from .wave22_class_control import candidates
                    audit=[]
                    for key in ALL:
                        post=stages[1]['source'].posterior(key);pin=stages[0]['source'].model.source_pin
                        tv_set=sorted(candidates(w,bank,post,pin));class_set=sorted(candidates(w,bank,post,pin,class_only=True))
                        audit.append(dict(key=key,posterior=list(post),tv_set=tv_set,class_set=class_set))
                    result['class_index_audit']=audit;save()
                    same=all(x['tv_set']==x['class_set'] for x in audit)
                    result['class_index_proven_equivalent']=same
                    for pol in (('qualified','nearest','derange1') if same else ('qualified','nearest','class_index','derange1')):
                        rec=[]
                        with repair_scope(core,stages[0],stages[1],pol,rec,witness=w,bank=bank,carrier=mode):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                        req(data_sha256(core.export_runtime_state())==frozen,'same fully frozen native owner after revision routing');result['repair_arms'][pol]=dict(post=post,transport=rec);save();print('repair',pol,post['completed_correct'],flush=True)
        result.update(status='complete',total_actual_ticks=result['train_ticks']+sum(a['post']['physical_ticks']for a in result['arms'].values())+sum(a['post']['physical_ticks']for a in result.get('repair_arms',{}).values()),wall_seconds=time.monotonic()-started);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('full','hard','lens','relation_only'),default='full');p.add_argument('--preflight',action='store_true');p.add_argument('--repair',action='store_true');p.add_argument('--repair-only',action='store_true');a=p.parse_args()
    if a.preflight:
        r,s,p=prepare(a.seed,a.assets);a.out.write_text(json.dumps(dict(rows=r,source=p,native_ticks=0),indent=2))
    else:run(a.seed,a.assets,a.out,a.mode,repair=a.repair or a.repair_only,repair_only=a.repair_only)
