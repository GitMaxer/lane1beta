"""Post-fit exhaustive synthetic truth audit; never feeds training/selection."""
import json,itertools
from pathlib import Path
import numpy as np
from experiment import *
rows=[]
for seed in SEEDS:
    ds,m,p=make_world(seed,"additive")
    y=np.concatenate((ds["old_train"][1],ds["new_train"][1]))
    edges=learned_edges(y)
    comb=np.array(list(itertools.product(range(LEVELS),repeat=FACETS)))
    ids=comb+np.arange(FACETS)*LEVELS
    one=np.zeros((len(comb),LEAVES));np.put_along_axis(one,ids,1.,axis=1)
    par=(one@m>0).astype(float);g=(par@p>0).astype(float)
    all_y=np.concatenate((one,par,g),axis=1)
    invalid=[(c,p) for c,p in edges if np.any((all_y[:,c]==1)&(all_y[:,p]==0))]
    rows.append({"seed":seed,"exhaustive_combinations":len(comb),"learned_edges":len(edges),"logical_noncontainment":invalid})
Path("edge_oracle_audit.json").write_text(json.dumps(rows,indent=2))
