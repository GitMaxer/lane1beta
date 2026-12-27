"""Offline role-transport witness on a synthetic disjoint-family corpus.

No real corpus, checkpoints, GPU, external services, learned model or runtime
policy change. The native VSA sensory, DG/CA3, DHT and Pool C readers operate on
a new declared toy receiver, whose entire state is verified per observation.
"""
from collections import Counter
import json
from pathlib import Path
import tempfile
import statistics
from types import SimpleNamespace
import torch

from ziwago.config import HippocampusCfg
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cognition.language.role_alignment import fit_span_alignment, transport_event


def sha(owner):
    return data_sha256(export_runtime_tree(owner))


def corpus(n_fit=4, n_eval=12):
    # All participants AND relation fillers disjoint across families; only
    # grammar markers shared. Opaque receipt token never occurs in a prompt.
    markers = ["performs", "upon", "receives", "from", "end", "unknown", "novel"]
    words = markers[:]
    families = []
    for i in range(n_fit+n_eval):
        # Multiple held-out lengths, paired views share exactly the role spans.
        a = [f"agent{i}"] + ([f"qualifierA{i}"] if i%2 else [])
        r = [f"relation{i}"] + ([f"qualifierR{i}"] if i%3==1 else [])
        b = [f"object{i}"] + ([f"qualifierB{i}"] if i%3==2 else [])
        labels = [f"receipt{i}F",f"receipt{i}R"]
        words.extend(a+r+b+labels)
        families.append((a,r,b,labels))
    vocab = {w:i for i,w in enumerate(words)}
    def ids(w): return [vocab[x] for x in w]
    def forms(a,r,b):
        return ids(a+["performs"]+r+["upon"]+b+["end"]), ids(b+["receives"]+r+["from"]+a+["end"])
    fit, evaluation = [], []
    for i,(a,r,b,labels) in enumerate(families):
        forward, alternate = forms(a,r,b)
        reverse, reverse_alt = forms(b,r,a)
        if i<n_fit:
            fit.append((forward,alternate))
        else:
            evaluation.append(dict(family=i, forward=forward, alternate=alternate,
                reverse=reverse, reverse_alt=reverse_alt, targets=ids(labels),
                negative_relation=forms(a,["novel"],b)[1],
                unknown_form=ids(b+["unknown"]+r+["from"]+a+["end"])))
    return vocab,fit,evaluation


def make_encoder(vocab,seed,tmp):
    # Native projection, synthetic raw token vocabulary. No claim about
    # GPT-2 BPE segmentation; these are already-declared sensor token IDs.
    p=Path(tmp)/"vocab.json"
    p.write_text(json.dumps(vocab))
    m=Path(tmp)/"merges.txt"
    m.write_text("#version: 0.2\n")
    core=Flat.__new__(Flat)
    core.vsa_encoder=CompositionalVSABPEEncoder(str(p),str(m),
        n_base=len(vocab),d_out=64,seed=seed)
    core._id_to_token_raw={v:k for k,v in vocab.items()}
    core._vec64_cache={}
    core._decoded_token_cache={}
    core.temporal_mode="bypass"
    # Finish all deterministic cold sensory cache population outside probes.
    for tid in vocab.values():
        core.get_vec64(tid)
        core.decode_token(tid)
    return core


def bag_similarity(left,right):
    a,b=Counter(left),Counter(right)
    return sum((a&b).values()) / sum((a|b).values())


def assess(seed, *, n_fit=4,n_eval=12,repeat_observation=True):
    vocab,fit,ev=corpus(n_fit,n_eval)
    mapping=fit_span_alignment(fit)
    calibration_tokens=set(t for pair in fit for ids in pair for t in ids)
    grammar={vocab[x] for x in ("performs","upon","receives","from","end")}
    heldout_tokens={t for row in ev for name in ("forward","alternate","reverse","reverse_alt") for t in row[name]}
    assert calibration_tokens & heldout_tokens == grammar
    assert not {t for row in ev for t in row["targets"]} & (calibration_tokens|heldout_tokens)
    with tempfile.TemporaryDirectory() as tmp:
        core=make_encoder(vocab,seed,tmp)
        memory=DualHippocampus(HippocampusCfg(n_ec=64,n_dg=256,n_ca3=128),
                              input_dim=64,seed=seed)
        hip=memory.episodic
        owners=[]
        for row in ev:
            for form,target in zip(("forward","reverse"),row["targets"],strict=True):
                ids=row[form]
                q=core.compute_stimulus_vec64(ids)
                ec=q.unsqueeze(0)
                dg=hip.dg_code(ec)
                ca3=torch.relu(dg @ hip.w_dg_ca3.T)
                # Independent stored events, not false chronology between
                # unrelated samples. Native CA3 association and replay store.
                hip.reset_ca3_sequence()
                hip.ca3_store_pair(ca3,ca3)
                # Second observation of the same event gives the native
                # sequence reader a within-event witness; no answer token.
                if repeat_observation:
                    hip.ca3_store(ca3)
                hip.reset_ca3_sequence()
                key=f"synthetic-{row['family']}-{form}"
                assert memory.store_episode(ec,dg,ca3,0.,0.,
                    language_payload={"key":key,"query":q,"target_ids":[target]})
                eid=hip.episodes[-1][5]["dht_episode_id"]
                owners.append(dict(episode=eid,family=row["family"],form=form,
                                   target=target,ids=ids))
        anchor=sha(memory)
        sensory_anchor=sha(core)
        def probe(ids):
            memory_before,sensory_before=sha(memory),sha(core)
            vec=core.compute_stimulus_vec64(ids)
            receipt=memory.verify(vec.unsqueeze(0))
            votes,status,diag=memory.language_evidence(
                SimpleNamespace(**receipt),vec,[],return_diagnostics=True)
            after=sha(memory),sha(core)
            assert (memory_before,sensory_before)==after==(anchor,sensory_anchor)
            return dict(
                query=ids,query_sha=data_sha256(vec),
                recalled_ids=receipt["recalled_episode_ids"],
                recall_scores=receipt["recall_scores"],
                ec_similarity=receipt["ec_similarity"],
                votes=[[k,v] for k,v in sorted(votes.items(),key=lambda x:(-x[1],x[0]))],
                vote_status=status,gate=diag,
                receiver_sha_before=memory_before,receiver_sha_after=after[0],
                sensory_sha_before=sensory_before,sensory_sha_after=after[1])

        cases=[]
        for row in ev:
            family=row["family"]
            for variant,form,target in (
                ("forward","forward",row["targets"][0]),
                ("alternate","forward",row["targets"][0]),
                ("reverse","reverse",row["targets"][1]),
                ("reverse_alt","reverse",row["targets"][1]),
                ("negative_relation",None,None),
                ("unknown_form",None,None)):
                ids=row[variant]
                aligned=transport_event(ids,[mapping])
                # The fit method saw only paired input sequences, never
                # target IDs or evaluation families. Labels used only here.
                expected=next((x for x in owners if x["family"]==family and x["form"]==form),None)
                scores=[(x["episode"],bag_similarity(ids,x["ids"])) for x in owners]
                m=max(v for _,v in scores)
                tie=[i for i,v in scores if v==m]
                baseline=probe(ids)
                candidate=probe(aligned)
                cases.append(dict(family=family,variant=variant,expected=expected,
                         lexical_tied_top_ids=tie,lexical_top_similarity=m,
                         changed=aligned!=ids,raw=baseline,aligned=candidate))
        assert sha(memory)==anchor and sha(core)==sensory_anchor
    return dict(seed=seed,mapping=mapping,vocab=vocab,fit=fit,eval=ev,
                receiver_anchor=anchor,sensory_anchor=sensory_anchor,
                owners=owners,cases=cases)


def aggregate(records):
    groups={}
    for run in records:
        for case in run["cases"]:
            variant=case["variant"]
            group=groups.setdefault(variant,dict(n=0,changed=0,lexical_unique=0,
                        lexical_tied=0,raw_top1=0,aligned_top1=0,raw_top5=0,aligned_top5=0,
                        raw_vote_top1=0,aligned_vote_top1=0,raw_any_vote=0,aligned_any_vote=0))
            group["n"]+=1
            group["changed"]+=case["changed"]
            expected=case["expected"]
            if expected:
                eid=expected["episode"]
                group["lexical_unique"]+=case["lexical_tied_top_ids"]==[eid]
                group["lexical_tied"]+=eid in case["lexical_tied_top_ids"] and len(case["lexical_tied_top_ids"])>1
            for arm in ("raw","aligned"):
                rec=case[arm]
                group[arm+"_any_vote"]+=bool(rec["votes"])
                if expected:
                    group[arm+"_top1"]+=rec["recalled_ids"][:1]==[eid]
                    group[arm+"_top5"]+=eid in rec["recalled_ids"]
                    group[arm+"_vote_top1"]+=bool(rec["votes"] and rec["votes"][0][0]==expected["target"])
    return groups


def separation(records):
    """Descriptive (no threshold fitted) positive/absent max vote and margin."""
    results={}
    for arm in ("raw","aligned"):
        positives,negatives,margins=[],[],[]
        for run in records:
            for c in run["cases"]:
                votes=c[arm]["votes"]
                maximum=votes[0][1] if votes else 0.
                if c["expected"] is None:
                    negatives.append(maximum)
                elif c["variant"] in ("alternate","reverse_alt"):
                    target=c["expected"]["target"]
                    positives.append(maximum)
                    margins.append(dict(votes).get(target,0.)-
                                   max((s for t,s in votes if t!=target),default=0.))
        def span(values): return [min(values),statistics.median(values),max(values)]
        auc=sum((a>b)+.5*(a==b) for a in positives for b in negatives)/(len(positives)*len(negatives))
        results[arm]=dict(positive_max_score_min_median_max=span(positives),
                          absent_max_score_min_median_max=span(negatives),
                          target_margin_min_median_max=span(margins),
                          positive_target_margins=sum(m>0 for m in margins),
                          descriptive_pooled_auc=auc)
    return results


if __name__=="__main__":
    torch.set_num_threads(1)
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-repeat",action="store_true",help="sequence-free negative control")
    args=parser.parse_args()
    runs=[assess(seed,repeat_observation=not args.no_repeat) for seed in (7,19,31)]
    print(json.dumps({"runs":runs,"summary":aggregate(runs),"separation":separation(runs)},sort_keys=True,indent=2))
