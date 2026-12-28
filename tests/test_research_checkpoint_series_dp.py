import hashlib,itertools,json,zlib
from ziwago.research.checkpoint_series import CheckpointSeries,CheckpointSeriesReader,HEADER,xor
from ziwago.research.checkpoint_series_dp import optimize_series,encode_json,_record

def test_dp_matches_bruteforce_small_and_exact_random_access():
    a=bytes(range(256))*2;b=a[:-1]+b"x";c=b[:-1]+b"y";d=bytes(reversed(range(256)))*2
    frames=[a,b,c,d,b];depth=2;best=None
    for flags in itertools.product((0,1),repeat=len(frames)-1):
        flags=(0,)+flags;r=[];pp=[];dep=0;ok=True
        for i,k in enumerate(flags):
            dep=dep+1 if k else 0
            if dep>depth:ok=False;break
            p=zlib.compress(xor(frames[i],frames[i-1]) if k else frames[i]);r.append(_record(frames[i],"xor" if k else "key",p,dep));pp.append(p)
        if ok:
            size=HEADER.size+len(encode_json(dict(max_depth=depth,records=r)))+sum(map(len,pp))
            best=size if best is None else min(best,size)
    blob,info=optimize_series(frames,max_depth=depth);assert info["total_bytes"]==best
    reader=CheckpointSeriesReader(blob,hashlib.sha256(blob).hexdigest())
    assert [reader.frame(i) for i in range(len(frames))]==frames
    greedy=CheckpointSeries(max_depth=depth)
    for f in frames:greedy.append(f)
    assert len(blob)<=len(greedy.pack())
