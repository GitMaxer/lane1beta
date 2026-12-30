"""Exact tokenizer-only audit; no Flat construction, no candidate uses label IDs."""
import argparse,importlib.util,json
from pathlib import Path
from compact_v7 import compact_inventory,compact_certificate,badge_component_plan,DirectionV7
from crossed_v7 import teacher
from typed_geometry import sha
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha((a.assets/f).read_bytes())==h
    tokfile=a.repo/'ziwago/app/tokenizer.py';spec=importlib.util.spec_from_file_location('v7_bpe_audit',tokfile);tok=importlib.util.module_from_spec(spec);spec.loader.exec_module(tok)
    tok._init_bpe_worker(str(a.assets/'vocab.json'),str(a.assets/'merges.txt'));vocab,merges,cache=tok._worker_bpe_state()
    rev={i:t for t,i in vocab.items()};assert len(vocab)==50257 and len(rev)==50257
    def encode(s):
        return [i for piece in tok._GPT2_PAT.findall(' '+s.strip())for i in tok._bpe_encode_piece(piece,vocab,merges,cache)]
    def decode(ids):return b''.join(bytes(tok._GPT2_BYTE_DECODER[c]for c in rev[i])for i in ids)
    panel=compact_certificate();rows=compact_inventory()
    for r,s in zip(panel['records'],rows):
        ids=encode(s.prompt);assert decode(ids)==b' '+s.raw and 50256 not in ids
        t=teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry');target=[] if t.response is None else encode(t.response)
        assert not target or(len(target)==1 and decode(target)==b' '+t.response.encode())
        r.update(prompt_ids=ids,teacher_only_target_ids=target,teacher_only_expected_sequence=[]if not target else target+[50256])
    badge=badge_component_plan()
    for r in badge['rows']:
        ids=encode(r['raw']);target=encode(r['teacher_only_response']);assert decode(ids)==(' '+r['raw']).encode()
        assert len(target)==1 and decode(target)==(' '+r['teacher_only_response']).encode()
        r.update(prompt_ids=ids,teacher_only_target_ids=target,teacher_only_expected_sequence=target+[50256])
    dirs=[]
    for seed in (3713,3719,3727):
        m=DirectionV7(enabled=True,seed=seed);gate=m.enroll([s for s in rows if s.split in ('fit','cal')]);assert gate['qualified']
        receipts=[]
        for s in rows:
            x=m.direction(s.raw);y=m.direction(s.raw,'global_sham')
            if s.category=='unknown_ref_geometry':assert x.direction is None and y.direction is None
            else:
                import numpy as np
                assert x.direction.shape==(64,)and y.direction.shape==(64,)and abs(float(np.linalg.norm(x.direction))-1)<1e-6
                assert abs(float(np.linalg.norm(y.direction))-float(np.linalg.norm(x.direction)))<1e-6 and x.anchor_sha==y.anchor_sha
                assert x.property_residual is None
            receipts.append(dict(source=s.source_id,status=x.status,candidate_digest=x.digest,sham_digest=y.digest,key_sha=x.source_key_sha,anchor_sha=x.anchor_sha,
                                 candidate_direction_sha=None if x.direction_bytes is None else sha(x.direction_bytes),
                                 sham_direction_sha=None if y.direction_bytes is None else sha(y.direction_bytes)))
        dirs.append(dict(seed=seed,gate=gate,receipts=receipts))
    out=dict(scope='exact tokenizer and source geometry only; no native owner, read, learning or output',tokenizer_sha=sha(tokfile.read_bytes()),assets_sha=ASSETS,
             visible_kind_tokens={v:encode(v)for v in ('metal','wood','stone')},compact=panel,badge_component_plan=badge,directions=dirs)
    a.out.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    print(out['visible_kind_tokens'], 'sources',len(rows),'known targets',sum(bool(r['teacher_only_target_ids'])for r in panel['records']),
          'direct badge prompts',len(badge['rows']),'qualified source directions',len(dirs))
if __name__=='__main__':main()
