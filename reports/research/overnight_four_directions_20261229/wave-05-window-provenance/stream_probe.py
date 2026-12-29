import argparse,json,hashlib,time
from pathlib import Path
from probe import core,IO,write_fixture
from tools.scalable_live import windows
from ziwago.app.scalable_corpus import records
from byte_window import safe_past,digest,occurrence
from stream import PastWindow
def run(a):
 c=core(a,81);rows=list(records(a.fixture,split='train'));out=[]
 for n in (1,2,3,4,8):
  for row in rows:
   ids=c.encode_text(row.answer);state=PastWindow()
   for i in range(n,len(ids),n):
    t,r=state.advance(c._id_to_token_raw,ids[i-n:i]);u,s=safe_past(c._id_to_token_raw,ids[:i],n);assert (t,r)==(u,s)
    # Resume from the committed prefix only; replay old chunks into fresh bounded state.
    restored=PastWindow()
    for j in range(0,i,n):v,w=restored.advance(c._id_to_token_raw,ids[j:j+n])
    assert (v,w)==(t,r)
    out.append(dict(chunk=n,cursor=row.cursor,offset=i,receipt=r,resume_exact=True))
 # Actual native locator collision across two equally sized immutable corpus files.
 files=[a.fixture.parent/'collision_a.jsonl',a.fixture.parent/'collision_b.jsonl']
 for p,answer in zip(files,('猫','狗')):
  p.write_bytes((json.dumps(dict(prompt='same prompt',answer=answer,group='g1'),ensure_ascii=False)+'\n').encode())
 ws=[next(windows(IO,c,p,2,0,0)) for p in files]
 native=[w.pair.event_address['event_id'] for w in ws]
 distinct=[occurrence(digest(p.read_bytes()),w.row.cursor,p.read_bytes(),0) for p,w in zip(files,ws)]
 assert native[0]==native[1] and distinct[0]!=distinct[1]
 a.out.write_text(json.dumps(dict(rows=out,rows_n=len(out),collision=dict(native=native,source_receipts=distinct)),ensure_ascii=False,indent=2))
 print('stream exact',len(out),'collision',native[0])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
