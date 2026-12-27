"""Actual reduced Flat strict-admission A/B; configuration enabled only per tick."""
import json,torch
from test_scco_integration import reduced
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree

def run(strict,learn):
 c=reduced(197,zones=3,width=32); c.learning_enabled=learn; c.life.training_active=learn
 g=torch.Generator().manual_seed(941)
 rows=[]
 for i in range(12):
    if i==6:c.chemistry.request_sleep()
    if strict:
        for col in c.moe_cortex.columns: col.dendrite.strict_event_integrity=True
    out=c.life.tick(c,torch.rand(64,generator=g),route_lock_ids=([0,1] if i%2==0 else [1,2]))
    if strict:
        for col in c.moe_cortex.columns: del col.dendrite.strict_event_integrity
    rows.append(dict(learn=learn,tick=c.chemistry.tick,state=data_sha256(c.export_runtime_state()),raw=data_sha256(export_runtime_tree(out))))
 return rows

def main():
 rows=[]
 for learn in (False,True):
    a,b=run(False,learn),run(True,learn)
    assert a==b
    rows.extend(a)
 print(json.dumps(rows,sort_keys=True,separators=(',',':')))

if __name__=='__main__':main()
