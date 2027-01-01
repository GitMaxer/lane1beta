"""Fresh preregistered four-related-target storage/amortization control.
All target methods and disjoint independent guard budgets unchanged."""
from .bench import run
if __name__=="__main__":
    import json
    print(json.dumps(run(279700,tuple((279700+i,"related")for i in (21,23,25,27)))),flush=True)
