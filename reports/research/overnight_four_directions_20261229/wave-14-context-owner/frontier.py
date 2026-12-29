"""Exact grouped source-code search with tie-complete factor frontier."""
from collections import defaultdict
import heapq,math
from conditional import score_parts
from packed import WIDTH
class FactorFrontier:
    def __init__(self,owners):
        self.owners=dict(owners);self.groups=defaultdict(list)
        for eid,row in self.owners.items():self.groups[row['source_code']].append(eid)
    def search(self,source,history,weight,k=5):
        if not math.isfinite(weight) or not 0<=weight<=1.1 or type(k) is not int or k<1:raise ValueError('invalid params')
        # All identical source codes are retained together, even across different texts.
        ordered=sorted(((1-(code^source).bit_count()/WIDTH,code) for code in self.groups),reverse=True)
        heap=[];visited=0;groups=0;context_ops=0
        for sim,code in ordered:
            # Strict bound. Equal score could hide a smaller ID.
            if len(heap)==k and sim+weight<heap[0][0]:break
            groups+=1
            for eid in self.groups[code]:
                row=self.owners[eid]
                h=1. if history is None else sum((a^b).bit_count() for a,b in zip(row['history_codes'],history))/(2*WIDTH)
                h=1-h
                score=sim+weight*h;entry=(score,-eid,sim,h)
                if len(heap)<k:heapq.heappush(heap,entry)
                elif entry>heap[0]:heapq.heapreplace(heap,entry)
                visited+=1;context_ops+=2 if history is not None else 0
        return dict(ranked=[(v,-i,s,h) for v,i,s,h in sorted(heap,reverse=True)],source_xor=len(ordered),
                    context_xor=context_ops,owners_visited=visited,groups_visited=groups)
