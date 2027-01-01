"""M466 actual ordered readback with fixed raw query, evolving source fact.

Research interpreter resolves observed BPE marker pairs and selects two
independently acquired role episodes. Physical owner stays frozen. The
internal selected clause cues necessarily differ when source M changes;
this is not fixed-64D dendritic intervention and not one free joint output.
"""
import hashlib,json
from ziwago.app import tokenizer as bpe
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from collections import defaultdict
from .benchmark_context_role_revision import prepare
from ..blue_wave19_context_source.learned_lexicon import learn,resolve
from .ordered_native_role_readback import readback
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

def isolated_codec(assets):
    vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt'
    verify(vp,VOCAB_SHA);verify(mp,MERGES_SHA)
    vocab=json.loads(vp.read_text());merges={};cache={}
    for line in mp.read_text().splitlines():
        s=line.strip()
        if not s or s.startswith('#version:'):continue
        parts=s.split(' ')
        if len(parts)==2:merges[tuple(parts)]=len(merges)
    rev={i:k for k,i in vocab.items()}
    def enc(text):return [i for piece in bpe._GPT2_PAT.findall(' '+text.strip())for i in bpe._bpe_encode_piece(piece,vocab,merges,cache)]
    def dec(ids):return bytes(bpe._GPT2_BYTE_DECODER[ch]for i in ids for ch in rev[i]).decode('utf-8',errors='replace')
    return enc,dec

def native_revision_probe(core,source,train,singles,frozen,*,seed,assets):
    native=dict(train=train,single=singles,frozen=frozen.state['runtime_sha256'])
    j,states=prepare(source,native);lookup={r['key']:r for r in train}
    train_source=[r for r in j['cases']if r['split']=='train']
    enc,dec=isolated_codec(assets)
    # Confirm isolated exact codec against the actual native entry point
    # without changing its process-local BPE cache across evaluation.
    with core.evaluation_context():
        for r in j['cases']:
            ids=core.encode_text(r['prompt'])
            assert ids==enc(r['prompt']) and core.decode_tokens(ids)==dec(ids)
    assert capture_native_checkpoint(core)==frozen
    lex=[learn(tuple((r['key'],r['prompt'],tuple(r['visible']))for r in train_source),enc,dec,s.source,dimensions=5)for s in states]
    held=[r for r in j['cases']if r['split']!='train']
    # Select only prospectively changed and protected plans from actual raw
    # query text and source model, not held expected labels or native outcomes.
    plans={}
    for r in held:
        per=[]
        for i,s in enumerate(states):
            status,v,_=resolve(lex[i],r['prompt'],enc,dec,s.source)
            if status!='observed_source_cue':raise ValueError('raw query grammar failed before native readback')
            p=s.plan(v,owner=s.bank.owner,generation=s.generation)
            per.append(p)
        plans[r['key']]=per
    changed=[];protected=[];seen=set()
    ordered=sorted(held,key=lambda r:hashlib.sha256((str(seed)+r['key']).encode()).digest())
    for r in ordered:
        p=plans[r['key']]
        if not all(p)or p[0].query in seen:continue
        if p[0].codes!=p[1].codes:
            changed.append(r);seen.add(p[0].query)
        elif p[0].query[4]!=1 and len(protected)<2 and all(plans[v['key']][0].query[4]!=p[0].query[4] for v in protected):
            protected.append(r);seen.add(p[0].query)
    if not changed:raise ValueError('no changed query has two independently acquired role witnesses on both versions')
    result=[]
    for group,rows in (('changed',changed),('protected',protected)):
        for r in rows:
            p=plans[r['key']]
            assert not states[1].verify(p[0]) and not states[2].verify(p[0])
            stale,_,_=resolve(lex[0],r['prompt'],enc,dec,states[1].source);assert stale=='stale_source'
            raw_bpe=tuple(enc(r['prompt']));stages=[]
            for i,s in enumerate(states):
                assert tuple(enc(r['prompt']))==raw_bpe and s.verify(p[i]) and capture_native_checkpoint(core)==frozen
                chosen=[lookup[k]['prompt']for k in p[i].roles]
                ev=readback(core,tuple(chosen),max_decisions=4,continuous=True)
                assert capture_native_checkpoint(core)==frozen
                actual=' '.join(k['observed_output']for k in ev['rows'])
                # Labels used only now, after actual readback and rollback.
                stages.append(dict(source=s.source,roles=list(p[i].roles),codes=list(p[i].codes),correct=ev['all_parts_completed'] and actual==r['expected'][i],observed=actual,evidence=ev))
            result.append(dict(group=group,key=r['key'],raw_query=r['prompt'],raw_bpe=list(raw_bpe),stale_refused=True,stages=stages))
            print('revision',seed,group,r['key'],[x['observed'] for x in stages],flush=True)
    return dict(owner=native['frozen'],source_pins=[s.source for s in states],source_offsets=[s.offsets for s in states],unique_changed=len(changed),unique_protected=len(protected),held_surfaces=len(held),qualified_by_version=[sum(v[i]is not None for v in plans.values())for i in range(3)],cases=result,execution_permitted=False)
