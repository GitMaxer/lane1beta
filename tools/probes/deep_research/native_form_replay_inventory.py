"""Research-only V632 preregistered source-form diversity at equal visits.

Use the same supplied factual answer and source identity, never source facts
deduced from heldout outputs. Forms are fixed before the experiment, all
encoded training/eval prompt overlaps rejected. No inference-time logic.
"""
from __future__ import annotations
from collections import Counter
import hashlib
from ziwago.app.data import TokenizedDialogPair

# Same two syntactic alternatives already present in A-wide source capture.
SOURCE_FORMS=("For element {n}, provide the chemical symbol.",
              "Give the symbol of the chemical element with atomic number {n}.")
# Heldout forms not equal to any canonical/wide/replay form or V629 reserve.
RESERVE_FORMS=("Atomic number {n}: what is its chemical symbol?",
               "For atomic number {n}, which symbol denotes the element?",
               "Name the chemical symbol of the element whose atomic number is {n}.")
SCHEDULES={"canonical":(0,0,0,0),"diverse":(0,1,0,2)}

def pair_id(pair):
    identity=(pair.source_dataset+"\0"+",".join(map(str,pair.stimulus_ids))+"\0"+
              ",".join(map(str,pair.response_ids)))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]

def make_replay_inventory(facts,encode,held_prompts, *, source_dataset="IUPAC:replay"):
    """Build both arms and exact planned receipts from caller-supplied sources.

    Each B identity gets four supervised answer exposures. Only stimulus form
    differs. No claim of identical physical clock cost for different lengths.
    """
    if not facts:raise ValueError("empty source inventory")
    keyset=set();all_prompts=set();variants=[]
    held={tuple(encode(p)) for p in held_prompts}
    for fact in facts:
        key=tuple(fact.key)
        if key in keyset:raise ValueError("duplicate source identity")
        keyset.add(key)
        ans=list(encode(fact.answer))
        prompts=[fact.prompt]+[form.format(n=key[0]) for form in SOURCE_FORMS]
        row=[]
        for form,prompt in enumerate(prompts):
            stimulus=list(encode(prompt));encoded=tuple(stimulus)
            if encoded in held:raise ValueError("encoded training/heldout overlap")
            if encoded in all_prompts:raise ValueError("duplicate encoded source prompt")
            all_prompts.add(encoded)
            pair=TokenizedDialogPair(source_dataset,stimulus,ans.copy())
            row.append((pair,dict(source_key=list(key),form=form,prompt=prompt,stimulus_tokens=len(stimulus),
                answer_ids=ans.copy(),pair_id=pair_id(pair))))
        variants.append(row)
    plans={};manifest={}
    for name,schedule in SCHEDULES.items():
        waves=[[row[form][0] for row in variants] for form in schedule]
        rows=[[row[form][1] for row in variants] for form in schedule]
        counts=Counter(tuple(r["source_key"]) for wave in rows for r in wave)
        if set(counts)!=keyset or set(counts.values())!={4}:raise RuntimeError("unequal source exposure")
        plans[name]=waves;manifest[name]=rows
    return plans,manifest

def verify_replay_visits(manifest,replay):
    expected=[[row["pair_id"] for row in wave] for wave in manifest]
    actual=[[r["pair_id"] for r in wave["pair_receipts"]] for wave in replay]
    if expected!=actual:raise ValueError("native ordered replay differs from preregistered form inventory")
    return dict(pairs=sum(map(len,expected)),target_tokens=sum(len(r["answer_ids"]) for wave in manifest for r in wave),
        stimulus_tokens=sum(r["stimulus_tokens"] for wave in manifest for r in wave))
