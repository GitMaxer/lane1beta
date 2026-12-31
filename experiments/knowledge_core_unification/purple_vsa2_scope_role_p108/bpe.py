"""Small ASCII GPT2 BPE codec for this authored English panel only."""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
PAT=re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

def byte_codes():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
    cs=bs.copy();n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    return dict(zip(bs,map(chr,cs)))

class BPE:
    def __init__(self,path):
        path=Path(path)
        for f,d in ASSETS.items():
            if hashlib.sha256((path/f).read_bytes()).hexdigest()!=d:raise ValueError("asset digest")
        self.vocab=json.loads((path/"vocab.json").read_text())
        lines=(path/"merges.txt").read_text().splitlines()
        self.rank={tuple(x.split()):i for i,x in enumerate(lines[1:]) if x}
        self.codes=byte_codes()

    @lru_cache(maxsize=16384)
    def token(self,part):
        word=tuple(self.codes[b] for b in part.encode("ascii"))
        while len(word)>1:
            pairs=list(zip(word,word[1:]))
            pair=min(pairs,key=lambda p:self.rank.get(p,float("inf")))
            if pair not in self.rank:break
            merged=[];i=0
            while i<len(word):
                if i+1<len(word) and (word[i],word[i+1])==pair:
                    merged.append(word[i]+word[i+1]);i+=2
                else:merged.append(word[i]);i+=1
            word=tuple(merged)
        return tuple(self.vocab[x] for x in word)

    def encode(self,text):
        if not text.isascii():raise ValueError("ASCII panel only")
        chunks=PAT.findall(text)
        assert "".join(chunks)==text
        return tuple(x for p in chunks for x in self.token(p))
