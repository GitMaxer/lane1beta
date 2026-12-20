"""Independent document-disjoint windows from the supplied two English corpora."""
import argparse,hashlib,json,random,zipfile
from pathlib import Path
from prepare_corpus_05 import encode,SOURCES
from ziwago.app import tokenizer as tok
ROOT=Path(__file__).resolve().parent

def prepare(archive,assets):
    old=json.loads((ROOT/'results/corpus_05.json').read_text());target=old['target_ids'];mapping={t:i for i,t in enumerate(target)}
    seen={r['document_sha256'] for rows in old['rows'].values() for r in rows};used={tuple(r['ids']) for rows in old['rows'].values() for r in rows};rng=random.Random(8031)
    previous=json.loads((ROOT/'results/corpus_07.json').read_text())
    seen.update(r['document_sha256'] for rows in previous['rows'].values() for r in rows)
    used.update(tuple(r['ids']) for rows in previous['rows'].values() for r in rows)
    previous=json.loads((ROOT/'results/corpus_08.json').read_text())
    seen.update(r['document_sha256'] for rows in previous['rows'].values() for r in rows)
    used.update(tuple(r['ids']) for rows in previous['rows'].values() for r in rows)
    tok._init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
    for n in ('vocab.json','merges.txt'):assert hashlib.sha256((assets/n).read_bytes()).hexdigest()==old['audit'][n]['sha256']
    rows={'train':[],'test':[]}
    with zipfile.ZipFile(archive) as z:
        for source in SOURCES:
            count={(phase,k):0 for phase in rows for k in range(len(target))};limits={'train':4,'test':2}
            with z.open('corpus/'+source+'.jsonl') as f:
                for line in f:
                    r=json.loads(line);text=r.get('text','').strip()
                    if not text:continue
                    h=hashlib.sha256(text.encode()).hexdigest();phase='test' if int(h[:8],16)%4==0 else 'train'
                    if h in seen:continue
                    ids=encode(text);choices=[i for i in range(2,len(ids)) if ids[i] in mapping and count[phase,mapping[ids[i]]]<limits[phase] and tuple(ids[i-2:i+1]) not in used]
                    if not choices:continue
                    i=rng.choice(choices);k=mapping[ids[i]];triple=ids[i-2:i+1];seen.add(h);used.add(tuple(triple));count[phase,k]+=1
                    rows[phase].append(dict(source=source,document_sha256=h,ids=triple,target=k,token_offset=i))
                    if all(v==limits[p] for (p,k),v in count.items()):break
            assert all(v==limits[p] for (p,k),v in count.items()),count
    for r in rows.values():rng.shuffle(r)
    data=dict(target_ids=target,target_tokens=old['target_tokens'],rows=rows,disjoint_from_I05=True,disjoint_from_I07=True,disjoint_from_I08=True)
    (ROOT/'results/corpus_10.json').write_text(json.dumps(data,indent=2));return data
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();r=prepare(a.archive,a.assets);print({k:len(v) for k,v in r['rows'].items()})
