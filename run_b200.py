"""Stable CLI. Keep checkpoint experiments independent of the activation study."""

import sys


def main():
    flags = set(sys.argv[1:])
    if flags.intersection({"--exp3", "--breakdown"}):
        from experiments.study import main as run
    else:
        if flags.intersection({"-h", "--help"}):
            print("Activation studies: --breakdown or --exp3. Use --exp3 --help for their options.\n")
        from experiments.checkpoints import main as run
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
