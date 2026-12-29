"""Native full joint wrapper admission, real generation, matched dynamic rollback."""
import argparse,copy,hashlib,json,random,subprocess
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.cortex.genesis_engine import EmergentOntologicalRoleDiscovery
from frame_guard import FrameGuard,digest
from merge_policy import explicit_priority
from fixtures import training,cases
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def clock(c):
    x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
    assert len(set(x))==1;return x[0]
def thash(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def aliases():
    o=EmergentOntologicalRoleDiscovery(n_bins=2048)
    rows=[(d,f'context{i:05d}',o._ctx_token_bits(f'context{i:05d}',d)) for d in (-2,-1,1,2) for i in range(2500)]
    by={}
    for d,w,b in rows:
        by.setdefault(b[0],set()).add(b)
        assert b[1]==(b[0]*1597334677+41)%2048 and b[2]==(b[0]*381271489+109)%2048
    # Native observer truncates these distinct identity cues to same first five.
    o.observe_sentence_stdp('alpha contextxxxxx omega')
    o.observe_sentence_stdp('alpha contextyyyyy omega')
    # Separate actual native seeded records; identical context fields for targets.
    p=EmergentOntologicalRoleDiscovery(n_bins=2048)
    p.observe_sentence_stdp('patient contract before review')
    p.observe_sentence_stdp('subject contrast before review')
    # Direct isolated controlled collision with truly same remaining neighbors.
    s=EmergentOntologicalRoleDiscovery(n_bins=2048)
    s.observe_sentence_stdp('contract targetone review')
    s.observe_sentence_stdp('contrast targettwo review')
    return {'sample':len(rows),'unique_first':len(by),'unique_triples':sum(len(v) for v in by.values()),
            'bucket_max_triples':max(map(len,by.values())),
            'identical_native_stem_context':torch.equal(s.word_context_sdr['targetone'],s.word_context_sdr['targettwo']),
            'actual_native_stem_sha':thash(s.word_context_sdr['targetone'])}
def run(a,seed,subset=None):
    if a.fixture=='heldout':
        from heldout import training,cases
    else:
        from fixtures import training,cases
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,
        cortical_shape=(4,256),speech_representation='coincidence',auto_load_checkpoint=False,
        integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;on=o.emergent_ontology;b=c.role_filler_binder;g=FrameGuard()
    original=on.register_training_pair
    observed=[];train_rows=[]
    def register(stim,resp,lr=1.5):
        d=original(stim,resp,lr=lr)
        observed.append(dict(prompt=stim,response=resp,discovery=d))
        return d
    on.register_training_pair=register
    for i,(family,p,r) in enumerate(training()):
        pair=TokenizedDialogPair('wave11-'+family,c.encode_text(p),c.encode_text(r))
        before=clock(c);n0=len(observed);sll0=int(c.spiking_language_loop.total_updates)
        result=o.train_wave_with_neuromodulator_reward([pair],wave_idx=i+1,training_modules='joint',query_preparation_mode='consistent')
        st=result['pair_training_statuses'][0]
        record=dict(family=family,prompt=p,response=r,seed=seed,before=before,after=clock(c),
            status=st['training_status'],module_updates=st['module_updates'],
            pair_id=st['pair_id'],sll_delta=int(c.spiking_language_loop.total_updates)-sll0,
            observed=copy.deepcopy(observed[n0:]),schema_count=len(on.schema_records),
            map=copy.deepcopy(b.dynamic_stdp_role_map))
        if st['training_status'] in ('partially_trained','fully_trained'):
            assert len(observed)==n0+1 and observed[-1]['prompt'].strip()==p and observed[-1]['response'].strip()==r
            g.observe(st['pair_id'],observed[-1]['prompt'],observed[-1]['response'])
        else:assert len(observed)==n0
        train_rows.append(record);print('train',seed,i,family,record['status'],record['sll_delta'],clock(c),record['observed'],flush=True)
    on.register_training_pair=original
    training_ticks=clock(c)
    assert len(g.rows)==len(observed)
    # Evaluation uses the actual public wrapper, not direct detached query only.
    # Restoring native runtime after each arm gives identical starting physical state.
    # Save the actual ontology and binder unchanged across every arm; only intercept
    # the binder's implicit extraction and discovery scoped to this single read.
    base_map=dict(b.dynamic_stdp_role_map);base_ont=on.export_state_dict()
    base_ledger=g.state();original_prepare=c._prepare_language_query;original_rewrite=b.rewrite_utterance_to_canonical_for_ca3
    original_extract=b.extract_slot_bindings;original_discover=on.discover_emergent_role_bindings
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    rows=[]
    for idx,(family,kind,txt,expected) in enumerate(cases()):
        if subset is not None and idx>=subset:break
        if a.kinds and kind not in a.kinds:continue
        receipt=g.analyze(txt);assert g.verify(txt,receipt)
        native_disc=original_discover(txt);native_implicit=original_extract(txt)
        for arm in a.arms:
            pre=[];rewrites=[]
            def rewrite(txt,bind):
                r=original_rewrite(txt,bind);rewrites.append(dict(text=txt,bindings=dict(bind),result=r));return r
            def prepare(*args,**kwargs):
                before=clock(c);out=original_prepare(*args,**kwargs);after=clock(c)
                h=c.life._last_hippo.hippo
                pre.append(dict(before=before,after=after,bindings=dict(kwargs['role_filler_bindings']),
                    raw_sha=thash(args[1]),resolved_sha=thash(c._decoder_query(out[0],out[1])),
                    hashes=[thash(v) for v in (h.ec,h.dg,h.ca3,c.life.hippo.episodic._context_ema)]))
                return out
            with c.evaluation_context():
                c._prepare_language_query=prepare;b.rewrite_utterance_to_canonical_for_ca3=rewrite
                if arm in ('explicit_only','guard'):b.extract_slot_bindings=lambda _txt:{}
                if arm=='priority':b.extract_slot_bindings=lambda _txt:explicit_priority(native_implicit,{k:v[0] for k,v in native_disc.items()})
                if arm=='guard':on.discover_emergent_role_bindings=lambda _txt:{k:(v,1.0) for k,v in receipt['bindings'].items()}
                before=clock(c)
                try:r=o.generate_response(txt,max_tokens=1,query_preparation_mode=a.mode)
                finally:
                    c._prepare_language_query=original_prepare;b.rewrite_utterance_to_canonical_for_ca3=original_rewrite
                    b.extract_slot_bindings=original_extract;on.discover_emergent_role_bindings=original_discover
                after=clock(c);assert len(pre)==1 and len(rewrites)>=1
                applied=dict(r['role_filler_bindings_applied'])
                assert applied==pre[0]['bindings'] and rewrites[0]['bindings']==applied
                if arm=='priority':assert applied==explicit_priority(native_implicit,{k:v[0] for k,v in native_disc.items()})
                if arm=='guard':
                    assert applied==receipt['bindings']
                    if applied:assert rewrites[0]['result']==receipt['canonical']
                row=dict(seed=seed,index=idx,family=family,kind=kind,source=txt,expected=expected,
                         arm=arm,mode=a.mode,before=before,after=after,physical_ticks=after-before,receipt=receipt,
                         native_discovery=native_disc,native_implicit=native_implicit,applied=applied,
                         query=pre[0],rewrites=rewrites,decoder=r.get('selected_decoder_decision_token_ids',[]),
                         output=r.get('pure_weight_generated_response',''))
                rows.append(row)
            assert clock(c)==training_ticks and b.dynamic_stdp_role_map==base_map and g.state()==base_ledger
        print('query',seed,idx,family,kind,expected,[(r['arm'],r['applied'],r['physical_ticks']) for r in rows[-3:]],flush=True)
    after_ont=on.export_state_dict()
    assert after_ont['schema_records']==base_ont['schema_records'] and after_ont['canonical_anchors']==base_ont['canonical_anchors']
    assert set(after_ont['word_context_sdr'])==set(base_ont['word_context_sdr'])
    assert all(torch.equal(v,base_ont['word_context_sdr'][k]) for k,v in after_ont['word_context_sdr'].items())
    return dict(seed=seed,fixture=a.fixture,mode=a.mode,training_ticks=training_ticks,training=train_rows,queries=rows,
                physical_ticks=training_ticks+sum(r['physical_ticks'] for r in rows),sll_updates=sum(r['sll_delta'] for r in train_rows),
                final_map=base_map,ledger_sha256=base_ledger)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[135,136]);p.add_argument('--subset',type=int);p.add_argument('--fixture',choices=['base','heldout'],default='base');p.add_argument('--mode',choices=['native','consistent'],default='consistent');p.add_argument('--kinds',nargs='+');p.add_argument('--arms',nargs='+',choices=['stock','explicit_only','guard','priority'],default=['stock','explicit_only','guard'])
    a=p.parse_args()
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert {n:hashlib.sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest() for n in ASSETS}==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    runs=[run(a,s,a.subset) for s in a.seeds]
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,
        aliases=aliases(),runs=runs,physical_ticks=sum(r['physical_ticks'] for r in runs)),f,ensure_ascii=False,separators=(',',':'),allow_nan=False);f.write('\n')
