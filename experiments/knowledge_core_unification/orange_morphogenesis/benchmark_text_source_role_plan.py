"""M464: existing Blue learned BPE grammar → strict Orange role plan.

TRAIN-only source text and observed visible categories train the marker grammar;
raw held text only is used to resolve and plan. Physical role witnesses come
from pinned actual M458 archive. Compare route IDs/support to M461 independently
executed plans, not owner fingerprints or new native outputs.
"""
from pathlib import Path
import argparse,hashlib,json,lzma
from ziwago.app import tokenizer as bpe
from ..blue_wave19_context_source.learned_lexicon import learn,resolve
from .source_role_readback_bank import SourceExample,AcquiredRole,SourceRoleReadbackBank
from .benchmark_factor_episode_composition import ARCHIVES
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
PINS={456101:'d524e30ca608dcff42433654fcd956617e8f254cc30c3edb9fdd716412895b6a',456111:'1bd39ed01d047ce7387e50cfd1245d902cc060992462db72e69f992902b1c6b7'}
LIVE='bef969a02be1b30a07b0b5057b92354254c529bbdf05d5f0b59a6a4a63683b0b'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def codec(assets):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt'
    verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    bpe._init_bpe_worker(str(v),str(m));vocab,merges,cache=bpe._worker_bpe_state();rev={i:k for k,i in vocab.items()}
    def enc(text):return [i for piece in bpe._GPT2_PAT.findall(' '+text.strip())for i in bpe._bpe_encode_piece(piece,vocab,merges,cache)]
    def dec(ids):return bytes(bpe._GPT2_BYTE_DECODER[ch]for i in ids for ch in rev[i]).decode('utf-8',errors='replace')
    return enc,dec
def run(archive,acquisition,assets,live):
    raw=archive.read_bytes();j=json.loads(lzma.decompress(raw));assert ARCHIVES[j['seed']]==sha(raw)
    native_raw=acquisition.read_bytes();n=json.loads(native_raw);assert PINS[n['seed']]==sha(native_raw) and n['archive_sha']==sha(raw) and n['status']=='complete'
    # Fit only from source TRAIN (never from held expected answers or visible factors).
    train={r['key']:r for r in j['cases']if r['split']=='train'};enc,dec=codec(assets)
    lex=learn(tuple((r['key'],r['prompt'],tuple(r['visible']))for r in train.values()),enc,dec,sha(raw),dimensions=5)
    rows=[SourceExample(tuple(r['visible']),tuple(r['expected_factors'][0]),r['key'])for r in train.values()]
    lessons={r['key']:r for r in n['train']};acq=[]
    for r in n['single']['rows']:
        if not (r['completed_correct'] and r['native_surface_verified'] and r['learned_eos'] and r['eventless_decisions']==0 and len(r['surface_ids'])==1):continue
        lesson=lessons[r['case_id']];src=train[lesson['source_case']];d=r['raw_decisions'][0]
        if d['vocabulary']==50257 and d['eventful'] and d['argmax']==r['surface_ids'][0]:
            acq.append(AcquiredRole(lesson['role'],lesson['code'],lesson['key'],src['key'],tuple(src['visible']),r['observed_receipt_sha256']))
    bank=SourceRoleReadbackBank(rows,acq,owner=n['frozen'],source_sha=sha(raw))
    held=[r for r in j['cases']if r['split']=='newjoint'];requests=[]
    for r in held:
        status,visible,spans=resolve(lex,r['prompt'],enc,dec,sha(raw))
        plan=bank.plan(visible,owner=bank.owner,generation=bank.generation)if status=='observed_source_cue' else None
        # Construct independent lexical surface permutation only from actual
        # recognized marker-value strings and reverse order; no labels.
        alt='; '.join(f"{z['marker']} {z['literal']}"for z in reversed(spans or ()))
        status_alt,visible_alt,_=resolve(lex,alt,enc,dec,sha(raw))
        altplan=bank.plan(visible_alt,owner=bank.owner,generation=bank.generation)if status_alt=='observed_source_cue' else None
        guard={}
        if spans:
            pairs=[f"{z['marker']} {z['literal']}"for z in spans]
            wrong=f"{spans[0]['marker']} qzzunknown"
            controls={'unknown':'; '.join([wrong]+pairs[1:]),'omitted':'; '.join(pairs[1:]),'duplicated':'; '.join(pairs+[pairs[0]])}
            for k,q in controls.items():
                status_bad,bad,_=resolve(lex,q,enc,dec,sha(raw));assert status_bad!='observed_source_cue' and bad is None;guard[k]=status_bad
        stale,_,_=resolve(lex,r['prompt'],enc,dec,'0'*64);assert stale=='stale_source'
        requests.append(dict(key=r['key'],status=status,visible_exact=visible==tuple(r['visible']),reordered_exact=visible_alt==visible and status_alt==status,
            plan=None if plan is None else list(plan.roles),supports=None if plan is None else [list(x)for x in plan.supports],
            reordered_plan_exact=altplan==plan,guard=guard,stale_source_refused=True))
    assert all(r['visible_exact'] and r['reordered_exact'] and r['reordered_plan_exact'] for r in requests)
    matching=None
    if live is not None:
        raw_live=live.read_bytes();assert sha(raw_live)==LIVE
        actual=json.loads(raw_live)['novel_source'];lookup={r['key']:r for r in actual['evals']}
        matching=sum(r['plan']==lookup[r['key']]['plan']and r['supports']==lookup[r['key']]['supports']for r in requests if r['plan'] is not None)
        assert matching==len(lookup)==sum(r['plan']is not None for r in requests)
    return dict(seed=n['seed'],source_sha=sha(raw),acquisition_sha=sha(native_raw),grammar_pin=lex.digest(),grammar_bindings=len(lex.bindings),held=len(held),unique_visible=len({tuple(r['visible'])for r in held}),
                acquired=len(acq),plans=sum(r['plan']is not None for r in requests),actual_m461_plan_id_matches=matching,requests=requests,additional_native_ticks=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--archives',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    base=Path(__file__).parent
    out=[run(a.archives/f'{blue}.json.xz',base/f'M458_NATIVE_ROLES_{seed}_PHASE_RESULTS.json',a.assets,
        base/'M461_NOVEL_SOURCE_ROLE_READBACK_456101_RESULTS.json' if seed==456101 else None)for seed,blue in ((456101,11543),(456111,11549))]
    print([(r['seed'],r['grammar_bindings'],r['held'],r['plans'],r['actual_m461_plan_id_matches'])for r in out])
    a.out.write_text(json.dumps(dict(complete=True,scope='existing Blue learned actual-BPE literal grammar and archived acquired-role bank; source text routing only, no additional native ticks',panels=out),indent=2,sort_keys=True)+'\n')
