"""Fresh, controlled four-word cohorts for external replication of the ablation."""
from dataclasses import replace

from tools.probes.frontier_bidirectional_panel import SCENES, panel

COHORTS = {
    1889: ("wear", "{} now wears {}", "What color is {} wearing?", "Which person wears {}?"),
    1890: ("paint", "the {} looks {}", "Which color describes the {}?", "Which item looks {}?"),
    1891: ("act", "{} usually {}", "What does {} usually do?", "Which person usually {}?"),
    1892: ("carry", "{} holds the {}", "What does {} hold?", "Who holds the {}?"),
}


def transfer(seed):
    family, clause, forward, reverse = COHORTS[seed]
    left, right = SCENES[family][:2]
    trials = []
    for t in panel("expanded"):
        if t.family != family:
            continue
        facts = [clause.format(left[i], right[i ^ t.swap]) for i in (0, 1)]
        scene = " and ".join(facts[::-1] if t.order else facts)
        q = forward.format(left[t.focus]) if t.source == "left" else reverse.format(right[t.focus])
        trials.append(replace(t, prompt=scene[0].upper()+scene[1:]+". "+q))
    return right+left, trials
