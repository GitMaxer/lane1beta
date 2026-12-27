"""Deterministic CPU parity fixture (run independently on baseline and candidate)."""
import json
import torch
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

def run():
    g=torch.Generator().manual_seed(4202)
    rows=[]
    for deep in (False,True):
        for center in (False,True):
            tree=DendriticTree(16, 24, n_branch=7, seed=13, enable_deep_7level=deep)
            tree.center_basal_drive=center
            for i in range(24):
                b=3 if 6<=i<16 else 1
                x=torch.randn((b,24),generator=g)
                s=(torch.rand((b,16),generator=g)>.8).float()
                apical=torch.randn((1 if i%2 else b,16),generator=g)*5-58
                dt=(.5,1.,2.,3.)[i%4]
                tree.apply_theta_ca_shift((i%5)-2.)
                receipt=[]
                v=tree.step(x,s,apical,dt,plateau_receipt=receipt)
                if i%2:
                    tree.learn(x_in=x)
                rows.append(dict(deep=deep,center=center,i=i,
                                 state=data_sha256(export_runtime_tree(tree)),
                                 out=data_sha256(v), receipt=data_sha256(receipt[0])))
                if i%4==3:
                    tree.advance_idle(3.5)
                    rows.append(dict(deep=deep,center=center,i=i,phase='idle',
                                     state=data_sha256(export_runtime_tree(tree))))
    return rows
if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
