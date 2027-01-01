"""Independent actual source Pin-only revision and explicit capability retirement."""
from pathlib import Path
import json
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_fast_tape_jan01.law import train,rebind
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from .observer import Observer
seed=20831
w=World(seed);w.initial();o=w.calibration;PersistentAtlas.attach(o);b=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000);obs=Observer(b);_,_,chosen,_,_=train(obs.tape,seed,features=(17,));law=chosen[17];before=obs.tape.roots_for(17);assert obs.law_ready(law)
change,status=obs.write(tuple(revision(w.fit[0],1,0,.2,restore=True)));after=obs.tape.roots_for(17);assert change.status=='source_and_memory_current'and status.law_ready and before[0]==after[0]and before[1]!=after[1]and after[2]>before[2]and not law.current()
new=rebind(law);assert new.spec is law.spec and new.current()and obs.law_ready(new);state=b._state();assert obs.rebuild().law_ready and b._state()==state and not new.current() and not obs.law_ready(new)
result=dict(seed=seed,feature=17,source_epoch_before=state[0]-2,source_epoch_after=state[0],semantic_equal=before[0]==after[0],provenance_changed=before[1]!=after[1],version_before=before[2],version_after=after[2],old_capability_stale=True,rebind_same_spec=True,explicit_same_epoch_rebuild_retired=True,source_mutation_count=2,scope='actual source-only capability check, not prediction outcome or native tick')
Path(__file__).with_name('rebind_result.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
