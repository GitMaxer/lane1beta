"""Frozen HMT14 requalification of the Y395 source-excluded physical bridge."""
SEEDS=(25701,25703,25707)
if __name__=='__main__':
    from ..y395 import native
    native.SEEDS=SEEDS
    native.main()
