from tools.probes.native_refined_guard_replication_v674 import independent_inventory,KNOWN,U_TRAIN,U_HELD,V_HELD,LOW_HELD,CAL_IDS
from tools.probes.native_source_availability_cue_v673 import inventory as old_inventory


def test_independent_source_train_and_held_identifiers():
    facts,alt,cases,lessons=independent_inventory();old,_,old_cases,old_lessons=old_inventory()
    assert len(facts)==len(alt)==4 and len(lessons['contrast'])==8
    assert {f.key[0] for _,f in facts}.isdisjoint({f.key[0] for _,f in old})
    ids=set(KNOWN)|set(U_TRAIN)|set(U_HELD)|set(V_HELD)|set(LOW_HELD)
    assert len(ids)==20 and ids.isdisjoint(CAL_IDS)
    old_ids={int(c.case_id.split('-')[-1]) for g in old_cases.values() for c in g}
    assert ids.isdisjoint(old_ids)
    assert not {p for seq in lessons.values() for p,_ in seq}&{c.prompt for g in ('R','U','S','V','L','M') for c in cases[g]}
    assert len(cases['K'])+len(cases['B'])+len(cases['R'])+len(cases['S'])==16
