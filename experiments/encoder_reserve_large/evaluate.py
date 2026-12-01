"""Evaluate the separately locked larger-reserve acceptance criteria."""

from experiments.encoder_reserve_next.evaluate import main

DOMAINS = ("FER2013", "COIL100", "RESISC45", "Omniglot")

if __name__ == "__main__":
    main(DOMAINS, balanced_gate=True)
