"""Fresh final source-issued identity gate and actual target cap control."""
import json
from .fixture import family,build
from .prior import learn
from .bench import source_summary,target_run,source_lifecycle
def run():
    a,b=279601,279611;fa=family(a);fb=family(b)
    ba=[build(a,fa,"related","anchor"),build(a+2,fa,"related","validation"),build(a+6,fa,"related","validation")]
    bb=[build(b,fb,"related","anchor"),build(b+2,fb,"related","validation"),build(b+6,fb,"related","validation")]
    pa,la,ra=learn(ba,a);pb,lb,rb=learn(bb,b)
    A=source_summary(ba,pa,ra);B=source_summary(bb,pb,rb)
    target,caps,metrics,specs,mem,q,report=target_run(279621,fa,"related",pa,pb)
    life=source_lifecycle(pa,la,ba[0],target,caps.get("transfer_matched"),mem,q,pb)
    return dict(replicate=279600,source_a=A,source_b=B,targets=[report],compression={},lifecycle=life)
if __name__=="__main__":print(json.dumps(run()),flush=True)
