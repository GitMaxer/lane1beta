from tools.probes.native_role_crossover_v635 import B,A,UNKNOWN_TRAIN,UNKNOWN_HELD,inventory
from tools.probes.native_event_admission_v629 import NEW_B
from tools.probes.native_order_margin_v627 import B as OLD_B

def test_independent_source_and_exposure_inventory():
    facts,held,(u_train,u_held)=inventory()
    assert not set(B)&(set(A)|set(UNKNOWN_TRAIN)|set(UNKNOWN_HELD)|set(NEW_B)|set(OLD_B))
    assert len(facts)==6 and len(held)==36 and len(u_train)==10 and len(u_held)==12
    assert len({c.prompt for c in held})==36
    assert not {f.prompt for f in facts}&{c.prompt for c in held}
    assert not {c.prompt for c in u_held}&set(u_train)
    assert all(f.answer.strip()==B[int(f.key[0])] for f in facts)
