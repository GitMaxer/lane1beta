"""Fresh prospective held capture uses exact Y508 trained protocol, different
predeclared owners only; no fitting or gate tuning."""
from experiments.knowledge_core_unification.yellow.y508 import capture
FRESH=(28191,28193,28195,28197,28199)
capture.TRAINED=tuple(capture.TRAINED[:9])+FRESH
if __name__=='__main__':capture.main()
