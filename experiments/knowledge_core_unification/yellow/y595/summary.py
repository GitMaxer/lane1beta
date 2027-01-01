import json,sys
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y594.summary import summary
SEEDS=(28561,28563,28567)
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1]),SEEDS),indent=2))
