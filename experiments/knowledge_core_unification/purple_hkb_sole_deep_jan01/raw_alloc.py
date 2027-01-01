from pathlib import Path
from sole_world import create
from bench23 import SEEDS
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import source_cost
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
out=[]
for seed in SEEDS:
 w=create(seed,'raw');b=w['body'];m=b.gate.issued.memory;a=m.allocation();s=source_cost(b.owner,b.gate.incidence,b.gate.issued.root);numeric=a['payload']+a['directory']+a['generation_and_epoch'];pins=8*len(m.pages)+128;out.append(dict(seed=seed,terminal_count=w['terminal_count'],allocation=s|dict(m_wire=numeric,m_payload=a['payload'],m_directory=a['directory'],m_generation_epoch=a['generation_and_epoch'],authority_page_pins=pins,combined=s['total']+numeric+pins,pages=a['pages'],slots=a['slots']),authority_heap=heap(b.gate)));print(seed,numeric,flush=True)
Path('raw-allocation.json').write_bytes(encode(out))
