"""Actual repository BPE, detached lexical policy comparison only."""
import argparse,json
from hashlib import sha256
from pathlib import Path
from ziwago.app import tokenizer as t
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .lexical_spans import LexicalTokenizer
else:
 from lexical_spans import LexicalTokenizer

COMPOUND=(('held-3','held-11'),('rack_31','rack_32'),('unit-A','unit-B'),('v1.2','v1.3'),('slot/7','slot/8'),('port:9','port:8'),('site@x','site@y'),('w-α','w-β'),('сектор-3','сектор-4'),('患者-1','患者-2'))
NUMERIC=(('3','11'),('-3','3'),('+3','3'),('3.14','3.15'),('0.5','.5'),('1,000','1000'),('2026-01-01','2026-01-02'),('12:30','12:31'),('#7','#8'))
CONTROLS=('Report the measurement of source.','Hello, world!','the cat and the dog.','the, a, an!','!!!')

class TokenOnly:
 CONTENT_STOP=Flat.CONTENT_STOP
 encode_text=Flat.encode_text
 clause_content_ids=Flat.clause_content_ids
 def decode_token(self,i):return bytes(t._GPT2_BYTE_DECODER[c] for c in self.inv[i]).decode('utf-8',errors='replace')

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 vp=a.assets/'data/gpt2/vocab.json';mp=a.assets/'data/gpt2/merges.txt';t._init_bpe_worker(str(vp),str(mp));v,_,_=t._worker_bpe_state();owner=TokenOnly();owner.inv={i:s for s,i in v.items()};assets=(sha256(vp.read_bytes()).hexdigest(),sha256(mp.read_bytes()).hexdigest());contract=LexicalTokenizer(owner.inv,t._GPT2_BYTE_DECODER,Flat.CONTENT_STOP,asset_sha=assets)
 def one(text):
  ids=owner.encode_text(text);legacy=owner.clause_content_ids(ids);r=contract.plan(ids,expected_bytes=(' '+text.strip()).encode());return dict(text=text,ids=ids,legacy=legacy,lexical=r.selected_ids,lexemes=[dict(text=l.text,kind=l.kind,retained=l.retained,token_indices=l.token_indices) for l in r.lexemes],raw_sha=r.raw_sha)
 out={}
 for family,pairs,template in (('compound',COMPOUND,'Report the measurement of source {}.'),('numeric',NUMERIC,'Quantity {}.')):
  rows=[]
  for x,y in pairs:
   m,n=one(template.format(x)),one(template.format(y));rows.append(dict(a=m,b=n,legacy_collision=m['legacy']==n['legacy'],lexical_collision=m['lexical']==n['lexical']))
  out[family]=dict(pairs=len(rows),legacy_collisions=sum(r['legacy_collision'] for r in rows),lexical_collisions=sum(r['lexical_collision'] for r in rows),rows=rows)
 controls=[one(x) for x in CONTROLS];out['ordinary_controls']=dict(exact=sum(tuple(x['legacy'])==x['lexical'] for x in controls),rows=controls)
 out.update(scope='actual GPT2 BPE token-only; no physical cue/vector or native efficacy claim',tokenizer_sha=contract.tokenizer_sha,policy_sha=contract.policy_sha,vocab_merge_shas=assets)
 a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False));print({k:{kk:vv for kk,vv in v.items() if kk!='rows'} for k,v in out.items() if isinstance(v,dict)})
if __name__=='__main__':main()
