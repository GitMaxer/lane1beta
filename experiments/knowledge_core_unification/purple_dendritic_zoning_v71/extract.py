"""Extract only fixed first source-only V17f stimulus samples, not teacher outcomes."""
import argparse,ast,base64,gzip,hashlib,json,math,struct
from pathlib import Path
RAW='685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def extract(raw):
    h=hashlib.sha256();n=0;begins={};selected={}
    with gzip.open(raw,'rb')as f:
        for l in f:
            n+=1;h.update(l);r=json.loads(l)
            if r['stage']=='v17_source_begin'and (r.get('source_id','').startswith('g12-A-A_train-')or r.get('source_id','').startswith('g12-B-B_train-')):
                if r['source_id'] not in selected:begins[r['lesson']]=r
            elif r['stage']=='v17_source_selected'and r.get('lesson') in begins:
                b=begins.pop(r['lesson'])
                if b['source_id'] in selected:continue
                require(b['source_only'] is True and r['source_only'] is True and r['output_authority'] is False and r['foreign_fallback'] is False,'native literal source-only selection')
                require(r['source_id']==b['source_id']and r['source_sha']==b['source_sha']and r['source_instance_sha']==b['source_instance_sha']and r['occurrence_sha']==b['source_occurrence_sha'],'actual source occurrence join')
                pair,role,attr=ast.literal_eval(b['route'])
                require(len(pair)==2 and pair[0]!=pair[1]and role in ('sender','recipient')and attr in ('color','symbol'),'fixed supplied source factors')
                rawv=r['base'];bv=base64.b64decode(rawv['b64'],validate=True)
                require(rawv['dtype']=='float32'and rawv['shape']==[64]and len(bv)==256 and hashlib.sha256(bv).hexdigest()==rawv['raw_sha'],'actual native base source vector')
                v=struct.unpack('<64f',bv);require(all(map(math.isfinite,v)),'finite source vector')
                first=b['raw_bpe_ids'][0];require(first in (12258,41035),'observed Dawn/Night token context')
                selected[b['source_id']]=dict(source=b['source_id'],lesson=b['lesson'],source_sha=b['source_sha'],source_instance_sha=b['source_instance_sha'],
                    occurrence_sha=b['source_occurrence_sha'],pair=list(pair),role=role,attribute=attr,context_token=first,base=rawv)
    require(n==6873 and h.hexdigest()==RAW,'complete pinned V17f raw')
    require(len(selected)==32,'fixed complete A/B source panel')
    return dict(raw_sha=RAW,selection='first occurrence of each A/B train literal source, source-only base before transport, no response/teacher fields',rows=sorted(selected.values(),key=lambda x:x['source']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(extract(a.raw),indent=2,allow_nan=False)+'\n')
