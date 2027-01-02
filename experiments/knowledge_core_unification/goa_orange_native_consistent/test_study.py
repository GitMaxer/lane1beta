from .study import SEEDS,MODES
from experiments.knowledge_core_unification.goa_orange_native_discriminative.study import schedule,stock_gate

def test_original_schedule_and_public_mode_contract():
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    import inspect
    assert set(MODES)<=Flat.QUERY_PREPARATION_MODES
    assert 'query_preparation_mode' in inspect.signature(Flat.train_wave_with_neuromodulator_reward).parameters
    assert 'query_preparation_mode' in inspect.signature(Flat.pure_neural_generate_response).parameters
    assert len(SEEDS)==3 and MODES==('native','consistent')
    for s in SEEDS:
        q=list(schedule(s));assert len(q)==10 and [r[1]for r in q]==['A']*6+['B']*4
