"""Fresh separate source families + two related targets, exact duplicate
storage floor and all lifecycle/observed fact regressions (locked final)."""
from .bench import run
if __name__=="__main__":
    import json
    print(json.dumps(run(279500,((279521,"related"),(279523,"related")))),flush=True)
