"""Independent Y395 protocol replication, frozen HMT-7 source; no tuned held answers."""
SEEDS = (25301, 25303, 25307)

if __name__ == '__main__':
    from ..y395 import native
    native.SEEDS = SEEDS
    native.main()
