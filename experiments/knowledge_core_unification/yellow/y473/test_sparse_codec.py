import numpy as np,pytest,torch
from dataclasses import replace
from types import SimpleNamespace
from .sparse_codec import pair,valid,make_plan

def tree(missing):
 k=7;d=14;mask=torch.tensor(np.repeat(np.arange(k),2));w=torch.zeros((k,d));
 for b in range(k):w[b,2*b:2*b+2]=torch.tensor([.1+.01*b,.2+.01*b]) if b not in missing else -.01
 return SimpleNamespace(k=k,d=d,w_syn=w,mask=mask,w_branch_cascade=torch.eye(k),enable_deep_7level=True)

def test_real_masked_branches_no_invention():
 trees=(tree({2}),tree({4,6}));pos=(tuple(range(16)),tuple(range(16)));c=pair(trees,pos);assert all(x.k==5 for x in c);assert 2 not in c[0].actual_branches and 4 not in c[1].actual_branches and 6 not in c[1].actual_branches
 op=np.ones((4,2,7),bool);mp=make_plan(c,trees,op);mp.verify(trees);assert all(len(a)==16 for a in mp.temporal.assignments)
 for z,a in enumerate(mp.temporal.assignments):assert all(c[z].actual_branches[b] in [r[0] for r in valid(trees[z])] for p,t,b in a)
 with pytest.raises(ValueError):make_plan(c,trees,np.ones((3,2,7),bool))
 with pytest.raises(ValueError):make_plan((replace(c[0],actual_branches=(0,1,2,4,5)),c[1]),trees,op)
 trees[0].w_syn[0,0]=4
 with pytest.raises(ValueError):mp.verify(trees)

def test_refuse_too_few_positive_branches():
 with pytest.raises(ValueError):pair((tree({0,1,2,3,4}),tree(set())),(tuple(range(16)),)*2)

def test_frozen_native_summary():
 import json
 from pathlib import Path
 rows=json.loads(Path(__file__).with_name('actual.json').read_text());assert len(rows)==3 and sum(r['ticks'] for r in rows)==508
 arms=[a for r in rows for a in r['attempts']];assert len(arms)==12
 assert sum(a['arms'][0].get('receipt')=='qualified_observation' for a in arms)==9
 assert sum(a['matched'] and a['arms'][0].get('receipt')=='qualified_observation' and a['arms'][1].get('receipt')=='refused' for a in arms)==8
 assert rows[0]['full_map']==[True,False] and rows[0]['k']==6 and sum(a['matched'] for a in rows[0]['attempts'])==3
