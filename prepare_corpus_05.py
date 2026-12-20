"""Inspect the user-supplied archive, select document-disjoint real contexts.
No corpus text is copied into the integration release. Only IDs, hashes and counts.
"""
import argparse,collections,hashlib,json,random,zipfile
from pathlib import Path
from ziwago.app import tokenizer as tok
ROOT=Path(__file__).resolve().parent
SOURCES=('tinystories_gpt4_train_sample','ud_ewt_train_sentences')

def encode(text):
    v,m,c=tok._worker_bpe_state()
    return [i for p in tok._GPT2_PAT.findall(' '+text.strip()) for i in tok._bpe_encode_piece(p,v,m,c)] if text.strip() else []

def decode(ids,rev):
    return bytes(tok._GPT2_BYTE_DECODER[c] for i in ids for c in rev[i]).decode('utf8')

def digest(x):return hashlib.sha256(x).hexdigest()

def prepare(archive,asset_dir):
    asset_dir.mkdir(parents=True,exist_ok=True)
    audit={}; pools={}; rng=random.Random(501); seen=set()
    with zipfile.ZipFile(archive) as z:
        for name in ('vocab.json','merges.txt'):
            data=z.read('tokenizer/'+name);(asset_dir/name).write_bytes(data);audit[name]={'sha256':digest(data),'bytes':len(data)}
        tok._init_bpe_worker(str(asset_dir/'vocab.json'),str(asset_dir/'merges.txt'))
        v,m,_=tok._worker_bpe_state();rev={i:s for s,i in v.items()}
        assert set(v.values())==set(range(len(v))) and len(v)==50257 and len(m)==50000
        audit.update(vocab_size=len(v),merge_count=len(m),corpora={})
        for name in z.namelist():
            if not name.endswith('.jsonl'):continue
            source=Path(name).stem;counts=collections.Counter();licenses=collections.Counter();n=0;tested=0;roundtrip=0
            pools[source]={'train':[],'test':[]}
            with z.open(name) as f:
                for line in f:
                    r=json.loads(line);n+=1;counts[r.get('language','unknown')]+=1;licenses[r.get('license','not specified')]+=1
                    text=next((r[k] for k in ('text','prompt','instruction','context') if isinstance(r.get(k),str) and r[k].strip()),'')
                    if not text:continue
                    if tested<24:
                        ids=encode(text);tested+=1;roundtrip+=decode(ids,rev)==' '+text.strip()
                    if source not in SOURCES:continue
                    text=text.strip();h=digest(text.encode());split='test' if int(h[:8],16)%4==0 else 'train'
                    if h in seen or len(pools[source][split])>=1000:continue
                    seen.add(h); ids=encode(text)
                    if len(ids)>=3:pools[source][split].append((h,ids))
            audit['corpora'][source]=dict(records=n,languages=dict(counts),declared_licenses=dict(licenses),roundtrip_checked=tested,roundtrip_exact=roundtrip)
        assert all(r['roundtrip_checked']==r['roundtrip_exact'] for r in audit['corpora'].values())
    # Select classes only from training documents (no held-out frequency inspection).
    ct=[collections.Counter(i for _,ids in pools[s]['train'] for i in ids[2:]) for s in SOURCES]
    eligible=[i for i in ct[0] if rev[i].startswith('Ġ') and len(rev[i][1:])>=2 and rev[i][1:].isascii() and rev[i][1:].isalpha() and ct[1][i]>=20]
    target=sorted(eligible,key=lambda i:(-min(c[i] for c in ct),i))[:6];assert len(target)==6
    used_doc=set();used_window=set(); rows={'train':[],'test':[]}
    for split,n in [('train',8),('test',6)]:
        for source in SOURCES:
            docs=pools[source][split].copy();rng.shuffle(docs)
            for k,tid in enumerate(target):
                got=0
                for h,ids in docs:
                    if h in used_doc:continue
                    pos=[p for p in range(2,len(ids)) if ids[p]==tid and tuple(ids[p-2:p+1]) not in used_window]
                    if not pos:continue
                    p=rng.choice(pos);triple=tuple(ids[p-2:p+1]);used_doc.add(h);used_window.add(triple)
                    rows[split].append(dict(source=source,document_sha256=h,ids=list(triple),target=k,token_offset=p));got+=1
                    if got==n//2:break
                assert got==n//2,(split,source,tid,got)
        rng.shuffle(rows[split])
    audit['total_records']=sum(r['records'] for r in audit['corpora'].values());audit['sample_documents']={s:{p:len(v) for p,v in pools[s].items()} for s in SOURCES}
    result=dict(target_ids=target,target_tokens=[decode([i],rev) for i in target],rows=rows,audit=audit)
    (ROOT/'results/corpus_05.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();r=prepare(a.archive,a.assets);print(r['target_tokens'],{k:len(v) for k,v in r['rows'].items()},r['audit']['total_records'])
