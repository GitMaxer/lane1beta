"""Reproducible detached certificate decision fuzz, not native physical evidence."""
import torch
from ziwago.research.cam_certified_anchor import CertifiedAnchorIndex,_cos
from ziwago.research.cam_sensory_anchor import select_ranked,SensoryPolicy

def main():
    n=exact=full=0
    for width in (32,128,256):
        for seed in range(10):
            g=torch.Generator().manual_seed(seed)
            anchors={j:torch.randn(width,generator=g) for j in range(64)}
            for frac in (.5,.75):
                index=CertifiedAnchorIndex(anchors,fraction=frac)
                qs=[anchors[j]+.5*torch.randn(width,generator=g) for j in range(8)]
                qs+=[torch.randn(width,generator=g) for _ in range(8)]
                for q in qs:
                    ranks=sorted([(j,_cos(q,v)) for j,v in anchors.items()],key=lambda x:(-x[1],x[0]))
                    for th,margin in ((.75,.2),(.4,.1),(.85,0.),(0.,0.)):
                        expected=select_ranked(ranks,SensoryPolicy("raw_scan_only",th,margin))
                        actual,r=index.search(q,threshold=th,margin=margin)
                        assert actual==expected and not r["bound_violation"]
                        n+=1;exact+=r["exact_evaluations"];full+=r["bound_evaluations"]
    print(dict(matched_decisions=n,exact_evaluations=exact,full_evaluations=full,saving=1-exact/full))
if __name__=="__main__":main()
