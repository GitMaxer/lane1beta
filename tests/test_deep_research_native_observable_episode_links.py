from itertools import permutations
from tools.probes.deep_research.native_observable_episode_links import VisibleEvent,match_links

def test_observable_cues_recover_shuffled_same_noun_source_not_hidden_ids():
    e=[VisibleEvent("description","flag","red","garden"),VisibleEvent("fact","flag","red","garden"),
       VisibleEvent("description","flag","blue","office"),VisibleEvent("fact","flag","red","office")]
    for order in permutations(range(4)):
        d=match_links([e[i] for i in order],mode="cue_guard")
        assert {(order[r["description"]],order[r["fact"]]) for r in d["links"]}=={(0,1),(2,3)}
        assert all(r["committed_at"]==max(r["description"],r["fact"]) for r in d["links"])

def test_cueless_identical_observations_no_unique_write():
    e=[VisibleEvent("description","flag","red",None),VisibleEvent("description","flag","blue",None),
       VisibleEvent("fact","flag","red",None),VisibleEvent("fact","flag","red",None)]
    r=match_links(e,mode="cue_guard")
    assert not r["links"] and all(q["status"]=="cue_missing" and not q["write"] for q in r["receipts"])
    baseline=match_links(e,mode="window")
    assert len(baseline["links"])==2 and [v["sign"] for v in baseline["links"]]==[-1,1]

def test_ambiguous_recurring_cue_declines_when_two_pending():
    e=[VisibleEvent("description","flag","red","garden"),VisibleEvent("description","flag","blue","garden"),
       VisibleEvent("fact","flag","red","garden")]
    r=match_links(e,mode="cue_guard")
    assert not r["links"] and r["receipts"][-1]["status"]=="ambiguous"
