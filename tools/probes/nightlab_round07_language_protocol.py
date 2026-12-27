"""Native same-prefix TF/free observation, disposable synthetic CPU only.
Free decoding receives no reference; teacher follows the already observed
native prefix only in a separate exact rollback transaction.
"""
from __future__ import annotations
import json
import argparse
import ast
from pathlib import Path
from contextlib import ExitStack
from contextlib import contextmanager
from unittest.mock import patch
import torch
from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import capture_native_observations


@contextmanager
def observed_distribution(core):
    native=type(core)._language_token_distribution; rows=[]
    def observe(self,q,prefix,pos,*args,**kwargs):
        fo=self.life.fo
        before_pending=bool(fo._boundary_pending); before_markers=int(fo.telemetry['boundary_markers'])
        tokens,logits,out,l5=native(self,q,prefix,pos,*args,**kwargs)
        rows.append(dict(position=pos,prefix=list(prefix),onset=bool(out.language_onset),
                         fo_pending_before=before_pending,
                         fo_markers_consumed=int(fo.telemetry['boundary_markers'])-before_markers,
                         logits=logits.detach().cpu().clone(),tokens=list(tokens),
                         feature=self.spiking_language_loop.last_features.detach().cpu().clone(),
                         ticks=[f.tick_id for f in out.zone_event_frames],
                         eventful=bool(self.spiking_language_loop.last_spike_nonzero),
                         physical_sha=data_sha256([(f.tick_id,f.active_zone_ids,f.mesh_final_source,f.mesh_activity,f.zone_afferents,f.spikes_by_zone) for f in out.zone_event_frames])))
        return tokens,logits,out,l5
    with patch.object(type(core),'_language_token_distribution',observe):yield rows


def summarize(rows):
    return [{**{k:v for k,v in r.items() if not torch.is_tensor(v)},
             'feature_sha':data_sha256(r['feature']),'logit_sha':data_sha256(r['logits'])} for r in rows]


def run(core):
    prompt='What sensory signals?'; anchor=data_sha256(core.export_runtime_state())
    out={'anchor_sha':anchor,'arms':{}}
    free_rows=None;surface=None
    for release in (False,True):
        with core.evaluation_context():
            with observed_distribution(core) as rows,capture_native_observations(core.spiking_language_loop) as cap:
                g=core.pure_neural_generate_response(prompt,max_tokens=4,release_adaptation=release)
            result={k:g[k] for k in ('selected_decoder_decision_token_ids','selected_surface_token_ids','generation_finish_reason','pure_weight_generated_response','eos_selected')}
            result.update(rows=summarize(rows),state_sha=data_sha256(core.export_runtime_state()),end_tick=int(core.chemistry.tick))
            assert len(cap.observations)==len(rows)
        result['restored_sha']=data_sha256(core.export_runtime_state())
        assert result['restored_sha']==anchor
        out['arms'][f'free_release_{release}']=result
        if not release:free_rows=rows;surface=g['selected_surface_token_ids']
    # Tiny stand-in encoder requires space-separated tokens; reconstruct
    # its text and assert exact correspondence (no retokenization mismatch).
    reference=' '.join(core.decode_token(t).strip() for t in surface[:3]);assert core.encode_text(reference)==surface[:3]
    with observed_distribution(core) as forced,capture_native_observations(core.spiking_language_loop) as cap:
        tf=core.teacher_forced_likelihood(prompt,reference,native_trace_diagnostics=True)
    restore=data_sha256(core.export_runtime_state());assert restore==anchor
    out['arms']['teacher']={'reference':reference,'reference_ids':surface[:3],
                            'predicted_token_ids':tf['predicted_token_ids'],'termination':tf['termination'],
                            'physical_ticks':tf['measured_physical_ticks'],'rows':summarize(forced),'restored_sha':restore}
    out['paired']=[{'position':a['position'],'prefix_equal':a['prefix']==b['prefix'],
                    'ticks_equal':a['ticks']==b['ticks'],'onset_equal':a['onset']==b['onset'],
                    'eventful_equal':a['eventful']==b['eventful'],'physical_equal':a['physical_sha']==b['physical_sha'],
                    'features_equal':torch.equal(a['feature'],b['feature']),
                    'logits_equal':torch.equal(a['logits'],b['logits']),
                    'feature_l2':float((a['feature']-b['feature']).norm()),
                    'logit_l2':float((a['logits']-b['logits']).norm())} for a,b in zip(free_rows,forced)]
    return out



def tied_fixture(first):
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    for i in range(32):core.dendritic_plateau_readout._ensure_token_col(i)
    loop=core.spiking_language_loop
    ids=[first]+[t for t in loop.token_ids if t!=first]
    loop.token_ids=ids; loop.token_to_col={t:i for i,t in enumerate(ids)}
    # Synthetic exactly tied projector: every registered column nonzero and
    # equal. Native full-vocabulary rank controls the result (no EOS masks,
    # no logits injection, no trained model change).
    column=loop.w_projector[:,0:1].clone();loop.w_projector=column.repeat(1,len(ids))
    encode=core.encode_text
    if first==7:
        core.encode_text=lambda text: [7 for _ in text.split()] if text.split() and all(w=='.' for w in text.split()) else encode(text)
    return core


def run_tie_control(core,first):
    anchor=data_sha256(core.export_runtime_state()); prompt='What sensory signals?'
    with core.evaluation_context():
        with observed_distribution(core) as free,capture_native_observations(core.spiking_language_loop):
            g=core.pure_neural_generate_response(prompt,max_tokens=3,release_adaptation=False)
        result={k:g[k] for k in ('selected_decoder_decision_token_ids','selected_surface_token_ids','generation_finish_reason','eos_selected')}
        result.update(state_sha=data_sha256(core.export_runtime_state()),end_tick=int(core.chemistry.tick),rows=summarize(free))
    assert data_sha256(core.export_runtime_state())==anchor
    reference='. .' if first==7 else 'What'
    with observed_distribution(core) as forced,capture_native_observations(core.spiking_language_loop):
        tf=core.teacher_forced_likelihood(prompt,reference,native_trace_diagnostics=True)
    assert data_sha256(core.export_runtime_state())==anchor
    assert free[0]['eventful'] and all(torch.equal(r['logits'],r['logits'][0].expand_as(r['logits'])) for r in free)
    assert free[0]['prefix']==forced[0]['prefix']==[]
    assert torch.equal(free[0]['logits'],forced[0]['logits'])
    assert result['selected_decoder_decision_token_ids'][0]==first
    # Both arms have a real EOS decision when the registered stop wins, but
    # only teacher forcing continues to a reference-derived later position.
    if first==core.eos_token_id:
        assert result['generation_finish_reason']=='learned_eos' and not result['selected_surface_token_ids'] and len(free)==1
        assert tf['predicted_token_ids']==[first] and tf['termination']['correct']
    else:
        assert result['selected_decoder_decision_token_ids']==[first]*3
        assert free[1]['fo_pending_before'] and free[1]['fo_markers_consumed']==1
        assert not forced[1]['fo_pending_before'] and forced[1]['fo_markers_consumed']==0
    return {'first_column':first,'anchor_sha':anchor,'restored_sha':data_sha256(core.export_runtime_state()),
            'free':result,'teacher':{'reference':reference,'predicted_token_ids':tf['predicted_token_ids'],
              'termination':tf['termination'],'physical_ticks':tf['measured_physical_ticks'],'rows':summarize(forced)},
            'paired':[{'position':a['position'],'prefix_equal':a['prefix']==b['prefix'],
              'physical_equal':a['physical_sha']==b['physical_sha'],
              'feature_l2':float((a['feature']-b['feature']).norm()),'logit_l2':float((a['logits']-b['logits']).norm())}
              for a,b in zip(free,forced)]}

def baseline_methods(core, path):
    """Only replace the two changed method bodies from the pinned base.
    Caller must independently check that these are the only production changes.
    Same owner + same process excludes pointer-ID differences in caches.
    """
    import ziwago.organism.flat as flat
    methods=('teacher_forced_likelihood','pure_neural_generate_response')
    parsed=ast.parse(Path(path).read_text()); found={}
    for node in ast.walk(parsed):
        if isinstance(node,ast.FunctionDef) and node.name in methods:found[node.name]=node
    assert set(found)==set(methods)
    compiled=ast.Module(body=[found[k] for k in methods],type_ignores=[])
    local={};exec(compile(compiled,str(path),'exec'),vars(flat),local)
    scope=ExitStack()
    for name in methods:scope.enter_context(patch.object(type(core),name,local[name]))
    return scope


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-flat',type=Path);args=parser.parse_args()
    torch.set_num_threads(1)
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    for i in range(32):core.dendritic_plateau_readout._ensure_token_col(i)
    a=run(core)
    if args.baseline_flat:
        with baseline_methods(core,args.baseline_flat):b=run(core)
        assert a==b, 'same-owner baseline/candidate ordinary receipt mismatch'
        a={'same_owner_same_process_raw_equal':True,'candidate':a,'baseline':b}
    controls=[]
    for first in (31,7):
        owner=tied_fixture(first); c=run_tie_control(owner,first)
        if args.baseline_flat:
            with baseline_methods(owner,args.baseline_flat):d=run_tie_control(owner,first)
            assert c==d, 'same-owner tied control differs'
        controls.append(c)
    a['synthetic_tied_controls']=controls
    print(json.dumps(a,sort_keys=True,allow_nan=False))

if __name__=='__main__':main()
