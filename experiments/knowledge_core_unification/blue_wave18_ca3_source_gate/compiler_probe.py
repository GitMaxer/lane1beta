"""Actual pinned GPT2 worker tokenizer, no physical ticks or encoder model fitting."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from ziwago.app import tokenizer as bpe
from .source_compiler import learn,resolve
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def run(assets):
    for f,h in ASSETS.items():assert sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    bpe._init_bpe_worker(str(assets/'data/gpt2/vocab.json'),str(assets/'data/gpt2/merges.txt'));vocab,merges,cache=bpe._worker_bpe_state();rev={i:k for k,i in vocab.items()}
    def enc(text):
        return [i for piece in bpe._GPT2_PAT.findall(' '+text.strip())for i in bpe._bpe_encode_piece(piece,vocab,merges,cache)]
    def dec(ids):
        return bytes(bpe._GPT2_BYTE_DECODER[ch]for i in ids for ch in rev[i]).decode('utf-8',errors='replace')
    aa=('amber','ivory','indigo');bb=('circle','triangle','square');data=tuple((f'{i}-{j}',f'Module {a} carries marker {b}. Report the badge.',(i,j))for i,a in enumerate(aa)for j,b in enumerate(bb)if i!=j)
    pin=sha256(json.dumps(data).encode()).hexdigest();compiler=learn(data,enc,dec,pin)
    rows=[]
    for f in ('The marker {b} lies beside module {a}.','Compare the reading from module {a} with marker {b}.','Which badge describes MARKER {b} on MODULE {a}?'):
        for i,a in enumerate(aa):
            for j,b in enumerate(bb):
                text=f.format(a=a,b=b);status,values,spans=resolve(compiler,text,enc,dec,pin)
                rows.append(dict(text=text,bpe=enc(text),status=status,visible=values,exact=values==(i,j),spans=spans))
    denied=[]
    for t in ('module amber marker circle module ivory','module amber marker circle marker triangle','module amber','module circle marker amber','module cobalt marker circle','marker cobalt module amber','module amber marker triangle marker triangle','module amberish marker circle'):
        s,v,sp=resolve(compiler,t,enc,dec,pin);denied.append(dict(text=t,bpe=enc(t),status=s,visible=v))
    return dict(assets=ASSETS,compiler=compiler.digest(),bindings=[vars(r)for r in compiler.bindings],fit=[dict(id=i,text=t,bpe=enc(t),observed=v)for i,t,v in data],held=rows,denied=denied,exact=sum(r['exact']for r in rows),refused=sum(r['visible']is None for r in denied),native_ticks=0,scope='actual_tokenizer_explicit_literal_role_markers_not_native_semantic_role_acquisition')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.assets);a.out.write_text(json.dumps(r,indent=2));print(r['exact'],r['refused'])
