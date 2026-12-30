"""Finite-field bilinear bent mask family for exact Walsh pointer scoring."""
import numpy as np
from hadamard_pointer import WalshBook,fwht
from osc_recognition import require,rng
# Coefficients include the leading term. Multiplication table permutation is checked.
POLYS={2:0b111,3:0b1011,4:0b10011,5:0b100101,6:0b1000011,7:0b10000011}

def mul(a,b,m):
 q=1<<m;require(m in POLYS and type(a)is int and type(b)is int and 0<=a<q and 0<=b<q,'bounded field element');v=0
 while b:
  if b&1:v^=a
  b>>=1;a<<=1
  if a&q:a^=POLYS[m]
 return v

def multiplication_table(m):
 require(m in POLYS,'supported finite field');q=1<<m;t=np.array([[mul(a,b,m)for b in range(q)]for a in range(q)],dtype=np.int32)
 require(np.all(t[0]==0)and all(np.array_equal(np.sort(t[a]),np.arange(q))for a in range(1,q)),'verified nonzero multiplication permutations');return t

def make(seed,d,vocab):
 b=WalshBook(seed,d,vocab);m=(d.bit_length()-1)//2;q=1<<m;require(d==q*q and m in POLYS and b.blocks<=q,'bounded bilinear basis family');table=multiplication_table(m);r=rng(seed,'bent-walsh-bilinear-v1',[d,vocab]);a=r.choice(q,b.blocks,replace=False);shared=r.integers(0,2,d,dtype=np.int8);x=np.repeat(np.arange(q),q);y=np.tile(np.arange(q),q);mask=[]
 for z in a:
  t=x&table[int(z),y];p=np.zeros(d,dtype=np.int8)
  for i in range(m):p^=((t>>i)&1).astype(np.int8)
  mask.append(np.packbits((1^p^shared).astype(np.uint8),bitorder='little'))
 b.masks=np.ascontiguousarray(mask,dtype=np.uint8);return b,dict(scheme='bent-bilinear-v1',q=q,polynomial=POLYS[m],coefficients=list(map(int,a)))

def exact_spectra(book):
 z=book.sign();q=int(np.sqrt(book.d));n=0
 for i in range(book.blocks):
  for j in range(i):
   s=fwht((z[i]*z[j]).astype(np.int32));require(np.all(np.abs(s)==q),'exact flat cross Walsh magnitude');n+=len(s)
 return n
