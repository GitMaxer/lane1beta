"""Independent chunked int64 dense cross-check of prospective C++ Walsh score kernel."""
import sys,json,time,resource,hashlib
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
q=Path(sys.argv[1]);library=FastWalsh(q/'walsh.so');rng=np.random.default_rng(4113)
book=WalshBook(4109,4096,50257);ids=np.arange(4096,dtype=np.int64);parity=np.array([(-1)**i.bit_count()for i in range(4096)],dtype=np.int64)
masks=np.unpackbits(book.masks,axis=1,bitorder='little',count=4096).astype(np.int64)*2-1
T=np.stack([rng.integers(-32768,32768,4096,dtype=np.int32),np.full(4096,-32768,dtype=np.int32),np.where(ids%2==0,-32768,32768).astype(np.int32)])
t=time.perf_counter();dense=np.empty((3,50257),np.int64)
for start in range(0,50257,128):
 i=np.arange(start,min(start+128,50257));v=masks[i//4096]*parity[(i%4096)[:,None]&ids[None,:]]
 dense[:,i]=T.astype(np.int64)@v.T
elapsed=time.perf_counter()-t
t=time.perf_counter();native=np.stack([library.scores(book,u)for u in T]);c_time=time.perf_counter()-t
np.testing.assert_array_equal(native,dense);np.testing.assert_array_equal(native,np.stack([book.scores(u)for u in T]))
r=dict(scope='synthetic prospective Walsh pointer IDs, not trained decoder',vocab=50257,dim=4096,queries=3,exact_scalar=3*50257,book_bytes=book.book_bytes,output_sha=hashlib.sha256(native.tobytes()).hexdigest(),dense_time_s=elapsed,cpp_one_shot_time_s=c_time,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
(q/'exact_walsh_check.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
