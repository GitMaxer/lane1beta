"""Exact parent native graph and consumer baseline."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase25 import SPECS,KEYS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def run(seed):
    c,*_=_build_forks(seed)
    pairs=[TokenizedDialogPair("cam_xxvi_synthetic_explicit_versions",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a,*_ in SPECS]
    dec=tuple(VersionDeclaration(rid,KEYS[k],None if rid=="b3" else a,start,end,"caller-fixture",supersedes)
              for q,a,k,rid,start,end,supersedes in SPECS)
    lineage=tuple((f"fact-{k}",i//2) for i,(_,_,k,*_) in enumerate(SPECS))
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c)
        idx=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=post,source_sha256=source,
                                namespace=data_sha256(["camxxvi",manifest,seed]),disposable=True)
        h=idx.owner;dht=h.vsa_dht;dual=c.life.hippo
        queries={k:{"first":tuple(dht.episode_slot_codes[idx.bindings[k].episode_id]),
                 "last":tuple(dht.episode_slot_codes[idx.bindings[6+k].episode_id])} for k in range(2)}
        graph=[dict(key=k,source_cue=source_cue,native=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5)) for k in range(2) for source_cue,cue in queries[k].items()]
        language=[]
        for k,key in enumerate(KEYS):
            query=h.episodes[k][5]["query"].clone()
            with c.evaluation_context(strict_content=True):
                for _ in range(24):
                    b=int(c.chemistry.tick)
                    c.life.tick(c,query.clone(),token_event=True)
                    out=c.life._last_hippo
                    raw,rawstatus,rd=dual.language_evidence(out,query,[],return_diagnostics=True)
                    language.append(dict(key=k,physical_tick=b+1,actual_native_recall_ids=list(out.recalled_episode_ids),
                                         raw_status=rawstatus,raw_diagnostics=rd,raw_votes=raw))
            assert _identity(c)==post
        return dict(seed=seed,source_sha256=source,graph=graph,language=language)
    finally:
        c.load_runtime_state(initial,remove_missing_attributes=True)
        assert _identity(c)==sha
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    with a.out.open("x") as f:json.dump(dict(fixtures=[run(s) for s in (17,31,53)]),f,indent=2,allow_nan=False)
