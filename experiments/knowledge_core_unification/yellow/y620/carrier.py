"""Live four-zone source carrier: actual route + independent replay before immediate readout."""
import json,random
from dataclasses import asdict
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y464.append_chart import start as chart_start,append
from experiments.knowledge_core_unification.yellow.y452.lexical_spans import LexicalTokenizer
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,verify_current
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment,tree,eq,raw
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y488.carrier import OnlineSupportObservation,serialize
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y497.typed_bridge import protect_history
from ziwago.organism.trainer_handoff import data_sha256
def make_core(seed,assets,m,sources):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
    assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2
    lex=LexicalTokenizer(core._id_to_token_raw,_GPT2_BYTE_DECODER,core.CONTENT_STOP,asset_sha=(ASSETS['vocab.json'],ASSETS['merges.txt']));chart=append(chart_start(core,lex,m),core,lex,m,key(sources[0]['id']))
    return core,lex,chart
def tree_rows(core):
 return [dict(w_syn=packed(t.dendrite.w_syn),mask=packed(t.dendrite.mask),cascade=packed(t.dendrite.w_branch_cascade),d=t.dendrite.d,k=t.dendrite.k,enable_deep_7level=bool(t.dendrite.enable_deep_7level)) for t in core.moe_cortex.columns]
def build_carrier(core,q,m):
 trees=tuple(c.dendrite for c in core.moe_cortex.columns);safe=safety(chemistry(core));g=choose(q.validate(m).h()>0,tuple(len(valid(t)) for t in trees),safe,active_cap=2);cs,p=build(q,m,g,trees,budget_multiple=1.)
 return g,cs,p
def phys_digest(r):
 return digest([r['segment']['chain'],r['segment']['start'],r['post_clock'],[raw(x) for x in r['segment']['records']]])
def verify_live_fence(core,q,m,rec,fence,core_scope,life_scope,receipt_sha):
    packet=q.validate(m)
    if type(rec) is not OnlineSupportObservation or rec.native_sha!=receipt_sha or core is not core_scope or core.life is not life_scope or rec.source_pin!=packet.source_pin or rec.field_sha!=packet.h_sha or rec.generation!=q.generation:
        raise ValueError('foreign live core/life or typed current source')
    current=dict(owner=state_hash(core),rng=rng_pin(),clock=clocks(core),weight=learned(core),source_pin=packet.source_pin,h_sha=packet.h_sha)
    if current!=fence:raise ValueError('stale live readout owner/RNG/clock/learned fence')
    return True

def carrier(core,q,m,g,cs,p,mode,counter,after,checkpoint=lambda *a:None):
    """Actual source carrier, caller owns evaluation context; consume only inside live scope."""
    assert mode in ('correct','sham')
    before=q.validate(m).payload;wt=learned(core);pre=state_hash(core);rp=rng_pin();t=clocks(core);initial_chemistry=chemistry(core);rows=tree_rows(core);live_trees=tuple(c.dendrite for c in core.moe_cortex.columns);assert tuple(g.safe)==tuple(safety(initial_chemistry));verify_current(q,m,g,live_trees,cs,p,budget_multiple=1.);l=begin(q,m,t[0],p.budget,p.scale);s=start(p,t[0])
    end,seg=advance(core,q,m,cs,p,s,mode,counter,checkpoint,64)
    # Audit the actual raw independently; JSON normalization matches prior independent verifier.
    seg=json.loads(json.dumps(seg));tt=tuple(tree(r) for r in rows);g2=choose(q.validate(m).h()>0,tuple(len(valid(t)) for t in tt),safety(initial_chemistry),active_cap=2);cs2,p2=build(q,m,g2,tt,budget_multiple=1.);assert g2==g and cs2==cs and p2==p
    assert seg['baseline']==pre and seg['start']==list(t)
    _,audit=audit_segment(dict(trees=rows,weight=wt),cs2,p2,mode,seg,s)
    assert audit['committed']==counter['committed'] and audit['speculative']==counter['preview']
    h=q.validate(m).h();mask=h>0;n=int(mask.sum());values=None;observed=0;err=None;chain=None
    if mode=='correct':
        ll=append_epoch(q,m,l,g,p,[r['receipt'] for r in seg['records']]) if seg['records'] else l
        v,seen=validate(q,m,ll);observed=int(seen.sum());err=float(np.max(abs(v-h)));chain=ll.chain
        if np.array_equal(seen,mask) and err<=1e-4:values=v.astype('<f8').tobytes()
    else:
        # Sham intentionally cannot issue physical factual support; independently replayed above.
        observed=0
    now=state_hash(core);cr=clocks(core);nr=rng_pin();assert q.validate(m).payload==before and learned(core)==wt and cr==(t[0]+audit['committed'],t[1]+audit['committed'])
    r=dict(mode=mode,geometry=asdict(g),plan=asdict(p),segment=seg,audit=audit,physical_ticks=audit['committed'],preview_ticks=audit['speculative'],source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,ledger_chain=chain,post_owner_sha=now,post_rng=nr,post_clock=cr,post_weight=wt,baseline=pre,baseline_rng=rp,baseline_clock=t,initial_chemistry=initial_chemistry,trees=rows)
    r['physical_digest']=phys_digest(r)
    rec=OnlineSupportObservation('qualified_online_support' if values is not None else 'refused','live_four_zone_actual_measured_positive_support' if values is not None else 'live_four_zone_control_or_incomplete',q.packet.source_pin,q.packet.h_sha,q.generation,p.identity,digest([r['physical_digest'],chain,now,cr,nr,wt,q.packet.source_pin,q.generation]),observed,n,256-n,sha256((~mask.reshape(2,128)).tobytes()).hexdigest(),err,values)
    r['typed_receipt']=serialize(rec);r['live_fence']=dict(owner=now,rng=nr,clock=cr,weight=wt,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha);r['current_map_guard']=dict(live_verify=True,independent_tree_rebuild=True,geometry_sha=g.identity,plan_sha=p.identity)
    # Only the immediate callback may consume the live receipt. No archive reconstruction.
    core_scope=core;life_scope=core.life;receipt_sha=rec.native_sha
    verify_live_fence(core,q,m,rec,r['live_fence'],core_scope,life_scope,receipt_sha)
    # Same-generation stale RNG negative; no native tick, exact private RNG restore.
    if rec.status=='qualified_online_support':
        old_random=random.getstate();refused=False
        try:
            random.random()
            try:verify_live_fence(core,q,m,rec,r['live_fence'],core_scope,life_scope,receipt_sha)
            except ValueError:refused=True
        finally:random.setstate(old_random)
        assert refused and verify_live_fence(core,q,m,rec,r['live_fence'],core_scope,life_scope,receipt_sha)
        r['same_generation_stale_rng_negative']=dict(refused=True,zero_native_ticks=True,owner_rng_clock_restored=True)
    after(r,rec)
    assert verify_live_fence(core,q,m,rec,r['live_fence'],core_scope,life_scope,receipt_sha) and q.validate(m).payload==before
    r['live_fence_post_exact']=True;return r
def history_with_diagnostic(core,lex,chart,bridge,m,q,horizon,checkpoint=lambda *a:None):
    pin=state_hash(core);rp=rng_pin();t=clocks(core);wt=learned(core);co={'committed':0,'preview':0};protected=None;rec0=None
    def callback(r,rec):
        nonlocal protected,rec0
        rec0=serialize(rec)
        if rec.status=='qualified_online_support':protected=protect_history(bridge,chart,core,lex,m,q,PacketPin.capture(q,m),rec)
    with core.evaluation_context():
        g,cs,p=build_carrier(core,q,m);r=carrier(core,q,m,g,cs,p,'correct',co,callback,checkpoint)
    assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t and learned(core)==wt
    return protected,dict(status='qualified_online_support' if protected is not None else 'refused',carrier=[dict(receipt=rec0,physical=r)],committed=co['committed'],speculative=co['preview'])
