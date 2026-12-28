from tools.probes.deep_research.native_selective_behavior_audit import classify_row,summarize_behavior

def row(**kw):return dict(completed_correct=False,content_exact=False,empty=False,eventless_decisions=0,immediate_eos=False,learned_eos=False,family_id="x",**kw)
def test_empty_is_not_abstention_and_unfinished_not_exact():
    assert classify_row({**row(),"empty":True,"eventless_decisions":1})=="eventless_empty"
    assert classify_row({**row(),"empty":True,"immediate_eos":True,"learned_eos":True})=="eventful_immediate_eos"
    assert classify_row({**row(),"content_exact":True})=="exact_content_unfinished"
    r=summarize_behavior(dict(rows=[row(),{**row(),"completed_correct":True}],case_count=2))
    assert r["counts"]=={"nonempty_wrong":1,"exact_completed":1}
