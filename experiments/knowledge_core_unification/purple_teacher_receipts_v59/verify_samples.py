"""Verify publication sample bytes without reconstructing the separate initial W."""
import gzip,hashlib,json
from pathlib import Path
import torch
from audit import decode
from capture import req,native_margins,V
from samples import hash_file
def main():
    here=Path(__file__).parent;m=json.loads((here/'ARCHIVE_MANIFEST.json').read_text());p=here/'teacher_samples.jsonl.gz'
    req(hash_file(p)==m['submitted_samples'],'sample compressed SHA')
    with gzip.open(p,'rb')as f:rows=list(f)
    req(len(rows)==2 and [hashlib.sha256(r).hexdigest()for r in rows]==m['raw_sample_sha256'],'sample exact raw SHA')
    a,b=map(json.loads,rows);req(a['lesson_id']==b['lesson_id']and (a['position'],b['position'])==(0,1) and a['W_after']==b['W_before'],'same observed lesson and W chain')
    for r in (a,b):
        score=decode(r['scores']);feat=decode(r['feature']);read=decode(r['read'])
        req(len(score)==V and len(feat)==len(read)>0,'sample dimensions')
        if r['scored']:
            req(r['margin']==native_margins(score,r['target']),'sample exact native margins')
            e=decode(r['writer']['error']);expected=-torch.softmax(score,dim=0);expected[r['target']]+=1
            req(torch.equal(e,expected),'sample exact CE direction')
        else:req(r['writer']is None and r['W_before']==r['W_after'],'no eventless writer')
    print('2 chronological sample receipts verified; full-matrix replay needs separately generated initial W. STOP and ONSET share exact W lineage.')
if __name__=='__main__':main()
