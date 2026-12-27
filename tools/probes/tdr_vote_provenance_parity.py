"""Cross-checkout *default* TDR/vote receipts; no opt-in argument required.

Use the same public GPT-2 assets and this script on baseline and candidate
checkouts. The candidate must emit the identical complete data-only result.
This is not a GPU benchmark, decoder policy or active recall intervention.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch

from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.config import HippocampusCfg
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256


def run(assets):
    torch.set_num_threads(1)
    rows=[]
    for seed in (17,53,97):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        encoder=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        vocab=[1883,4171,50256,40,198,13,257,262,345,616,318,428,464,1212,1123,1234,2223]
        idx=TokenCandidateIndex(encoder);idx.ensure_vocab(vocab)
        q=encoder.project_token_to_cortex(vocab[3]);prefix=[vocab[2],vocab[6]]
        for number,kw in enumerate((
            dict(budget=None),dict(budget=3),dict(budget=0),dict(budget=1,target_token=vocab[8]),
            dict(budget=3,reserved_tokens=[vocab[0],vocab[3]]),dict(budget=None,pool_c_prior=0.),
            dict(budget=None,pool_c_prior=10.),dict(budget=None,pool_a=0,pool_b=0,pool_c=0))):
            proposal=idx.propose(q,prefix,vocab,pool_c_scores={vocab[0]:.9,vocab[2]:.5,vocab[4]:.3},**kw)
            state={k:v for k,v in vars(idx).items() if k!='encoder'}
            rows.append(dict(kind='tdr',seed=seed,case=number,cols=proposal.cols,tokens=proposal.tokens,
                             report=proposal.report,index_sha256=data_sha256(state)))
        d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed)
        h=d.episodic;h.vsa_dht.next_ep_id=17
        ec=torch.randn(1,32,generator=torch.Generator().manual_seed(seed+7));dg=h.dg_code(ec)
        ca3=torch.relu(dg@h.w_dg_ca3.T);h.ca3_store(ca3);h.ca3_store(ca3)
        query=torch.arange(1,65,dtype=torch.float)
        assert d.store_episode(ec,dg,ca3,0,0,language_payload={'query':query,'target_ids':[1,3],'key':'actual'})
        rec=SimpleNamespace(**d.verify(ec));assert rec.recalled_episode_ids==[17]
        for number,(given,prefix) in enumerate(((rec,[]),(rec,[1]),(rec,[2]),(rec,[True]),(None,[]))):
            before=data_sha256(export_runtime_tree(d));got=d.language_evidence(given,query,prefix,return_diagnostics=True)
            after=data_sha256(export_runtime_tree(d));assert before==after
            rows.append(dict(kind='vote',seed=seed,case=number,votes=got[0],status=got[1],diag=got[2],
                             before=before,after=after))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--assets',type=Path,required=True)
    print(json.dumps(run(parser.parse_args().assets),allow_nan=False))
