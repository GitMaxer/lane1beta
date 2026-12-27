"""Independent actual production-path read-only control; no learned-language claim."""
import copy
import pytest
from test_trace_first_trainer import tiny
from ziwago.evaluation.native_generation_probe import GenerationCase, run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256

@pytest.mark.parametrize('prompt',['What neurons','Which noun','What sensory signals'])
def test_accepted_answers_do_not_enter_native_generation(tiny,prompt):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    before=data_sha256(tiny.export_runtime_state())
    kwargs=dict(max_tokens=4,max_seconds=60.)
    initial=run_native_generation_probe(tiny,[GenerationCase('c','f',prompt,('not the expected text',))],**kwargs)
    assert data_sha256(tiny.export_runtime_state())==before
    row=initial['rows'][0]
    actual=row['observed_output'].strip()
    second=run_native_generation_probe(tiny,[GenerationCase('c','f',prompt,(actual or 'different target',))],**kwargs)
    assert data_sha256(tiny.export_runtime_state())==before
    assert initial['cases_sha256'] != second['cases_sha256']
    first_native={k:v for k,v in row.items() if k not in ('content_exact','completed_correct')}
    second_native={k:v for k,v in second['rows'][0].items() if k not in ('content_exact','completed_correct')}
    assert first_native==second_native
    assert second['rows'][0]['content_exact']==bool(actual)
    assert not initial['release_permitted'] and not second['release_permitted']
    print(prompt,'ticks',row['physical_ticks'],'native',row['observed_output'],'finish',row['finish_reason'],'physical_digest',data_sha256(first_native),'restored',before)

def test_eventful_native_labels_remain_external():
    import random
    import numpy as np
    import torch
    from test_v19_spiking_language import tiny_core
    from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
    from ziwago.organism.trainer_handoff import _runtime_digests
    # Same small native fixture used by the prior production protocol seam test.
    py_rng=random.getstate();np_rng=np.random.get_state();torch_rng=torch.random.get_rng_state()
    try:
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206)
        core=tiny_core();core._neuromod_reference=core._raw_neuromod_gains()
        core.train_wave_with_neuromodulator_reward([
            TokenizedDialogPair('diagnostic-fixture',[1,3],[1,2,3,4,5,6,7],2.5)])
        # Release fast adaptation once during fixture construction, before
        # sealing the anchor. No change or training inside either diagnostic.
        core.moe_cortex.release_fast_spike_adaptation()
        before=_runtime_digests(core)[0]
        kw=dict(max_tokens=1,max_seconds=60.)
        def run(answer):
            v=run_native_generation_probe(core,[GenerationCase('c','f','What sensory signals?', (answer,))],**kw)
            assert _runtime_digests(core)[0]==before
            return v
        a=run('definitely not the model output'); text=a['rows'][0]['observed_output'].strip()
        assert text and a['rows'][0]['decision_ids']
        b=run(text)
        assert not a['rows'][0]['content_exact'] and b['rows'][0]['content_exact']
        def native(v):
            return {k:x for k,x in v['rows'][0].items() if k not in ('content_exact','completed_correct')}
        assert native(a)==native(b)
        print('eventful native label-control',text,'tokens',a['rows'][0]['decision_ids'],'physical ticks',a['physical_ticks'],'digest',data_sha256(native(a)),'anchor',before)
    finally:
        random.setstate(py_rng);np.random.set_state(np_rng);torch.random.set_rng_state(torch_rng)
