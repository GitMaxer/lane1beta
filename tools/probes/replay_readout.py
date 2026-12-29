"""Wave66 paired native endpoint probes, all restored to exact source."""
from tools.probes.causal_context_atlas import _require
from tools.probes.read_first_consolidation import _branch
from ziwago.organism.readout_coupling import compare_readouts,first_fault
from ziwago.scco.replay_mass import MASS_TOL

ENDPOINTS=(1,6)
INTERVENTIONS={
    "intact_repeat":("intact",False),
    "all_replay_slow_undo":("all_replay_slow",False),
    "exclusive_fresh_post_undo":("fresh_post_slow",False),
    "hippocampal_token_cues_off":("intact",True),
    "fresh_post_undo_and_cues_off":("fresh_post_slow",True),
}


def diagnose_endpoint(core,journal,intact,*,observe,cycle,applied_mass,check_time):
    """Same endpoint, identical prompt-only generation, independent readout changes.

    Only the journal's exact slow weights are edited. The independent cue arm
    uses the existing Wave49 flags, not a fabricated retrieval/score.
    No claim of reconstructing the corresponding no-replay history.
    """
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(core.chemistry.is_awake and journal.core is core and not journal.active,
             "Wave66 requires an awake owner-bound endpoint")
    endpoint=journal.endpoint()
    _require(abs(endpoint["actual_native_l1"]-applied_mass)<=MASS_TOL,
             "Unmatched native replay journal and physical transfer")
    tick=int(core.chemistry.tick)
    anchor=export_native_bundle(core)["export_sha256"]
    variants={}
    for arm,(mode,cues_off) in INTERVENTIONS.items():
        check_time()
        with _branch(core) as start:
            _require(start==anchor and int(core.chemistry.tick)==tick,"Unmatched readout state")
            with journal.intervene(mode) as edit:
                # The callback receives only a predeclared actuator flag, no
                # labels, targets, scores, case statistics or outcome options.
                panel=observe(token_cues_off=cues_off)
            _require(int(core.chemistry.tick)==tick,"Speculative readout advanced physical clock")
        _require(export_native_bundle(core)["export_sha256"]==anchor,"Readout endpoint failed rollback")
        variants[arm]={"intervention":edit,"token_cues_off":cues_off,"panel":panel,
                       "comparison":compare_readouts(intact,panel,core.eos_token_id)}
    matched=variants["intact_repeat"]["panel"]==intact
    for arm,v in variants.items():
        if not v["token_cues_off"] and v["intervention"]["contacts"]==0:
            _require(v["panel"]==variants["intact_repeat"]["panel"],
                     "Null slow-weight intervention changed the repeat")
    _require(journal.endpoint()==endpoint and not journal.active,"Readout altered journal provenance")
    return {"cycle":cycle,"start_sha256":anchor,"physical_tick":tick,"journal":endpoint,
            "intact_repeat_matched":matched,"source_restored":True,"release_permitted":False,
            "status":"PAIRED_NATIVE_DIAGNOSTIC_ONLY" if matched else "INCONCLUSIVE_UNMATCHED_REPEAT",
            "intact_faults":{k:first_fault(v,core.eos_token_id) for k,v in intact.items()},
            "variants":variants,
            "fresh_post_effect_given_cues_off":compare_readouts(
                variants["hippocampal_token_cues_off"]["panel"],variants["fresh_post_undo_and_cues_off"]["panel"],core.eos_token_id),
            "cue_effect_given_fresh_post_undo":compare_readouts(
                variants["exclusive_fresh_post_undo"]["panel"],variants["fresh_post_undo_and_cues_off"]["panel"],core.eos_token_id)}
