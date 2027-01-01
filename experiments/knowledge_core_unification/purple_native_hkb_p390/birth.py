"""P390 prospective exact-source birth gate for historical and common runtime."""
from ..purple_hmt_native_qualification_p367 import hmt3_requal as baseline
SEEDS=(12601,12607,12611)
CURRENT_COMMON=('c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743',255)

def main():
    baseline.SEEDS=SEEDS
    # Register a distinct, exact source mode. Do not relabel or modify legacy guards.
    baseline.RUNTIMES_QUAL['common-20270101']=CURRENT_COMMON
    baseline.main()

if __name__ == '__main__':
    main()
