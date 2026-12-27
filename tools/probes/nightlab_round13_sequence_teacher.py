"""Offline weighted answer-set objective against exact native CPU observations.

No teacher model, live training, decoder edits or installation. Declared finite
synthetic alternatives are mathematical weights, not model probabilities.
"""
from __future__ import annotations
import argparse, json, math, time
from collections import defaultdict, Counter
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256


def compile_paths(paths, vocab, eos):
    """Integer mass trie over complete content paths + exactly one terminal."""
    if type(eos) is not int or len(vocab)!=len(set(vocab)) or eos not in vocab:
        raise ValueError("invalid native vocab/EOS")
    if any(type(t) is not int or t<0 for t in vocab):
        raise ValueError("invalid native vocab")
    seen=set(); out=defaultdict(Counter)
    weights={}
    for content,mass in paths:
        if type(mass) is not int or mass<=0 or type(content) is not tuple or not content:
            raise ValueError("declared positive integer sequence mass required")
        if any(type(t) is not int or t==eos or t not in vocab for t in content) or content in seen:
            raise ValueError("noncanonical or duplicate complete content path")
        seen.add(content); weights[content]=mass
        full=content+(eos,)
        for i,t in enumerate(full):
            out[full[:i]][t]+=mass
    if not weights:raise ValueError("missing alternatives")
    assert sum(out[()].values())==sum(weights.values())
    return dict(out),weights


def score_lattice(paths, vocab, eos, receipts):
    trie,weights=compile_paths(paths,vocab,eos)
    total=sum(weights.values());eidx=vocab.index(eos)
    if set(receipts)!=set(trie):raise ValueError("incomplete or extraneous prefix receipt coverage")
    indices=[i for i in range(len(vocab)) if i!=eidx]
    if not indices:raise ValueError("native vocab must contain content")
    rows=[];lp={};covered_mass=0;total_mass=sum(sum(v.values()) for v in trie.values())
    hazard_total=content_total=ce_total=0.
    for prefix,nexts in sorted(trie.items()):
        r=receipts[prefix];mass=sum(nexts.values())
        if list(r['tokens'])!=list(vocab) or type(r['eventful']) is not bool:
            raise ValueError("native ordered vocabulary or event receipt mismatch")
        if tuple(r['prefix'])!=prefix:raise ValueError("native prefix mismatch")
        item=dict(prefix=list(prefix),mass=mass,teacher_next=dict(nexts),
                  teacher_eos=nexts[eos]/mass,eventful=r['eventful'],
                  raw_logits_sha=data_sha256(r['logits']),physical_sha=r.get('physical_sha'),
                  ticks=r.get('ticks'),feature_sha=data_sha256(r['feature']) if 'feature' in r else None)
        if not r['eventful']:
            rows.append({**item,'native_eos':None,'cross_entropy':None,'hazard_ce':None,'content_ce_conditional':None})
            continue
        z=r['logits'].detach().double()
        if z.shape!=(len(vocab),) or not bool(torch.isfinite(z).all()):
            raise ValueError("eventful native logits unavailable")
        logZ=torch.logsumexp(z,0);logC=torch.logsumexp(z[indices],0)
        logp=z-logZ; log_stop=z[eidx]-logZ; log_cont=logC-logZ
        qstop=nexts[eos]/mass
        hazard=-(qstop*float(log_stop)+(1-qstop)*float(log_cont))
        cmass=mass-nexts[eos]
        content_ce=(-sum(w*float(z[vocab.index(t)]-logC) for t,w in nexts.items() if t!=eos)/cmass
                    if cmass else None)
        ce=-sum(w*float(logp[vocab.index(t)]) for t,w in nexts.items())/mass
        mixed=hazard+(1-qstop)*(content_ce if content_ce is not None else 0.)
        # This is an independently calculated exact mathematical identity;
        # floating point tolerance scales with numerical cancellation.
        if not math.isclose(ce,mixed,rel_tol=1e-12,abs_tol=1e-12):
            raise AssertionError("stop/content factorization mismatch")
        covered_mass+=mass;lp[prefix]=logp
        ce_total+=(mass/total)*ce;hazard_total+=(mass/total)*hazard
        content_total+=(mass/total)*(1-qstop)*(content_ce if content_ce is not None else 0.)
        rows.append({**item,'native_eos':float(torch.exp(log_stop)),'cross_entropy':ce,'hazard_ce':hazard,
                     'content_ce_conditional':content_ce,'factorization_error':abs(ce-mixed),
                     'native_argmax':vocab[int(z.argmax())]})
    seq_nll={}
    for content in weights:
        full=content+(eos,)
        vals=[float(lp[full[:i]][vocab.index(t)]) for i,t in enumerate(full) if full[:i] in lp]
        seq_nll[content]=-sum(vals) if len(vals)==len(full) else None
    all_complete=all(v is not None for v in seq_nll.values())
    expected=sum(weights[k]*v/total for k,v in seq_nll.items()) if all_complete else None
    acceptable=(-float(torch.logsumexp(torch.tensor([-v for v in seq_nll.values()],dtype=torch.float64),0))
                if all_complete else None)
    if all_complete:
        assert math.isclose(ce_total,expected,rel_tol=1e-12,abs_tol=1e-12)
        assert math.isclose(expected,hazard_total+content_total,rel_tol=1e-12,abs_tol=1e-12)
        assert acceptable<=min(seq_nll.values())+1e-12
    return dict(prefixes=rows,complete=all_complete,expected_sequence_nll=expected,
                any_acceptable_nll=acceptable,expected_hazard_nll=hazard_total if all_complete else None,
                expected_weighted_content_nll=content_total if all_complete else None,
                partial_scored_mass_nll=ce_total if covered_mass else None,weighted_position_mass=total_mass,observed_position_mass=covered_mass,
                weighted_coverage=covered_mass/total_mass,
                sequences=[dict(content=list(k),mass=weights[k],native_nll=v) for k,v in seq_nll.items()])



def capture_shared_prefixes(core, prompt, trie, expected, eos):
    """External TF-only branch traversal of exact native observations.

    Preparation and distributions match the existing TF entry point.
    This is not a production cache: branch snapshots are local disposable
    before-images; the whole evaluation still rolls back exact raw state.
    """
    from tools.probes.nightlab_round07_language_protocol import observed_distribution
    anchor=data_sha256(core.export_runtime_state())
    count=0; tick_cost=0; split_receipts=[]
    start=time.perf_counter()
    with core.evaluation_context():
        before=core.chemistry.tick
        q_raw=core.compute_stimulus_vec64(core.encode_text(prompt))
        q_vec,poles,_=core._prepare_language_query(prompt,q_raw,use_ngrams=False,fast=True)
        q_vec=core._decoder_query(q_vec,poles)
        q_sha=data_sha256(q_vec)
        tick_cost+=int(core.chemistry.tick)-int(before)
        with observed_distribution(core) as observed:
            def visit(prefix):
                nonlocal count,tick_cost
                t=int(core.chemistry.tick)
                core._language_token_distribution(q_vec,list(prefix),len(prefix),
                    use_tdr=True,ablation=None,capture_channel_norms=True)
                tick_cost+=int(core.chemistry.tick)-t
                count+=1
                assert data_sha256(q_vec)==q_sha
                assert data_sha256(observed[-1])==data_sha256(expected[prefix]),"shared prefix differs from independently captured native receipt"
                children=[i for i in sorted(trie[prefix]) if i!=eos]
                split=core.export_runtime_state() if len(children)>1 else None
                if split is not None:
                    split_sha=data_sha256(split)
                for k,child in enumerate(children):
                    if k:
                        assert split is not None
                        core.load_runtime_state(split,remove_missing_attributes=True)
                        actual=data_sha256(core.export_runtime_state())
                        assert actual==split_sha
                        split_receipts.append(dict(prefix=list(prefix),before_image_sha=split_sha,restored_sha=actual))
                    visit(prefix+(child,))
            visit(())
            assert len(observed)==len(trie)==count
    assert data_sha256(core.export_runtime_state())==anchor
    return dict(unique_positions=count,physical_ticks_sum=tick_cost,all_receipts_exact=True,
                branch_restores=split_receipts,outer_anchor=anchor,outer_restored=data_sha256(core.export_runtime_state()),
                wall_seconds=time.perf_counter()-start)

def study(seed, silent=False):
    from tools.probes.nightlab_round05_native_response import fixture
    from tools.probes.nightlab_round07_language_protocol import observed_distribution
    c=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    if silent:
        for col in c.moe_cortex.columns:
            col.pyr.theta.fill_(250.);col.pyr.theta_base.fill_(250.)
    for t in range(32):c.dendritic_plateau_readout._ensure_token_col(t)
    prompt="What sensory signals?"
    declared=[("neurons",2),("neurons integrate",1),("sensory signals",1)]
    paths=[(tuple(c.encode_text(s)),w) for s,w in declared]
    ids=list(c.spiking_language_loop.token_ids);eos=int(c.eos_token_id)
    before=data_sha256(c.export_runtime_state())
    receipts={};runs=[];repeated=0
    try:
        start=time.perf_counter()
        for (reference,_),(path,_) in zip(declared,paths):
            with observed_distribution(c) as observed:
                result=c.teacher_forced_likelihood(prompt,reference,native_trace_diagnostics=True)
            assert result['available'] and result['termination']['available']
            assert data_sha256(c.export_runtime_state())==before
            assert len(observed)==len(path)+1
            event_flags=[bool(r['mesh_event_available']) for r in result['token_rank_trace']]+[bool(result['termination']['decision_available'])]
            nlls=[r['target_nll'] for r in result['token_rank_trace']]+[result['termination']['target_nll']]
            raw_path=path+(eos,)
            for pos,row in enumerate(observed):
                assert tuple(row['prefix'])==path[:pos] and row['eventful']==event_flags[pos]
                key=tuple(row['prefix'])
                if key in receipts:
                    assert data_sha256(receipts[key])==data_sha256(row),'same prefix depends on chosen later reference'
                    repeated+=1
                else: receipts[key]=row
                if event_flags[pos]:
                    expected=-float(torch.log_softmax(row['logits'].double(),0)[ids.index(raw_path[pos])])
                    assert math.isclose(expected,nlls[pos],rel_tol=2e-6,abs_tol=2e-6)
            runs.append(dict(reference=reference,path=list(path),physical_ticks=result['measured_physical_ticks'],
                             native_target_nlls=nlls,restored_sha=before))
        independent_wall=time.perf_counter()-start
        lattice=score_lattice(paths,ids,eos,receipts)
        trie,_=compile_paths(paths,ids,eos)
        shared=capture_shared_prefixes(c,prompt,trie,receipts,eos)
        shared['independent_teacher_physical_ticks']=sum(r['physical_ticks'] for r in runs)
        shared['independent_teacher_wall_seconds']=independent_wall
        # A separate native free run is never counted as teacher likelihood.
        with c.evaluation_context():
            with observed_distribution(c) as free:
                g=c.pure_neural_generate_response(prompt,max_tokens=4,use_ngrams=False,
                         beam_width=1,branch_factor=1,release_adaptation=False)
            free_receipts=[dict(prefix=r['prefix'],eventful=r['eventful'],physical_sha=r['physical_sha'],
                                logits_sha=data_sha256(r['logits']),tokens=r['tokens'],ticks=r['ticks']) for r in free]
            free_end=int(c.chemistry.tick)
        assert data_sha256(c.export_runtime_state())==before
        surface=tuple(g['selected_surface_token_ids'])
        complete_free=g['generation_finish_reason']=='learned_eos'
        return dict(seed=seed,silent_control=silent,native_vocab=ids,eos=eos,
            anchor_sha=before,restored_sha=data_sha256(c.export_runtime_state()),repeat_prefix_receipts=repeated,
            teacher_runs=runs,score=lattice,shared_prefix=shared,free=dict(decisions=g['selected_decoder_decision_token_ids'],
            surface=list(surface),finish=g['generation_finish_reason'],exact_declared_complete=complete_free and surface in dict(paths),
            receipts=free_receipts,physical_ticks=free_end))
    finally:c.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    torch.set_num_threads(1)
    result=dict(scope="fixed synthetic finite response alternatives scored by actual native tiny CPU receipts, not an external teacher model",
                studies=[study(19),study(73),study(19,True)])
    Path(a.output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
if __name__=='__main__':main()
