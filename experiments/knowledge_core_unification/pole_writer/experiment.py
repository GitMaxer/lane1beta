"""Independent actual writer arithmetic receipt panel on explicit source fixtures."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
import torch
from test_writer import Tests
from writer import Bank,ReadoutBanks
from pole_witness import PoleLedger

def run(seed):
 rng=np.random.default_rng(seed);f=Tests();f.setUp();q=rng.normal(size=64);f.q=(q/np.linalg.norm(q)).astype(np.float32);b0=Bank();l0=PoleLedger(2);b1,l1,d1=f.call(b0,l0,'first');stock=b1.clone();i=ReadoutBanks._imprint_ca3_pole(stock,torch.from_numpy(f.q),list(b'omega'),[],1.);b2,l2,d2=f.call(b1,l1,'other');assert d2.status=='APPEND_CANDIDATE'and i==0 and len(stock.w_ca3_attractors)==1 and len(b2.w_ca3_attractors)==2;assert torch.equal(b2.w_ca3_sdr[0],b1.w_ca3_sdr[0]);f.make('para','s1','a','first-alpha');expected=b2.clone([0]);ReadoutBanks._imprint_ca3_pole(expected,torch.from_numpy(f.q),list(b'first-alpha'),[],2.);b3,l3,d3=f.call(b2,l2,'para',f_mod=2.);assert d3.status=='MERGE_CANDIDATE'and torch.equal(expected.w_ca3_sdr[0],b3.w_ca3_sdr[0])and torch.equal(expected.sdr_column_usage,b3.sdr_column_usage);h=b3.digest();r,m,fail=f.call(b3,l3,'para',inject_failure=True);assert r is b3 and m is l3 and r.digest()==h;return dict(seed=seed,native_stock_cross_row=i,native_stock_sdr_bits=int((stock.w_ca3_sdr[0]>0).sum()),first_sdr_bits=int((b1.w_ca3_sdr[0]>0).sum()),stock_cross_added_bits=int(((stock.w_ca3_sdr[0]>0)&(b1.w_ca3_sdr[0]==0)).sum()),scoped_cross_row=d2.row,scoped_para_row=d3.row,unchanged_other=torch.equal(b2.w_ca3_sdr[1],b3.w_ca3_sdr[1]),rollback=fail.status=='REFUSE',old_bank=b0.digest(),first_bank=b1.digest(),scoped_cross_bank=b2.digest(),scoped_para_bank=b3.digest(),stock_cross_bank=stock.digest(),q=f.q.tolist(),source_rows=f.src,source_spans={k:{**getattr(f,k)[1].__dict__,'raw':getattr(f,k)[1].raw.decode()}for k in ('first','other','para')},sdr_coordinates={k:torch.nonzero(t>0).flatten().tolist()for k,t in [('first',b1.w_ca3_sdr[0]),('stock_union',stock.w_ca3_sdr[0]),('scoped_cross',b2.w_ca3_sdr[1]),('scoped_para',b3.w_ca3_sdr[0])]})
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1);t=time.monotonic();z=[run(s)for s in(3151,3163,3169)];a.out.write_text(json.dumps(dict(rows=z,wall_s=time.monotonic()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
