# SmallThinker model code (verbatim copy)

From https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct,
revision a24932bb880c85c04c794283202a9194b1b42709 (2025-07-31), Apache-2.0.

    modeling_smallthinker.py       sha256 a9920fc131f784e2a604a6028075b83330c2968546c7647d5361c9bd8704562a
    configuration_smallthinker.py  sha256 56b9359093a9efdaad4ba1a3e065e5d1259e0c6a7274419362721204bd670aff

Written for transformers 4.53.3 (imports HybridCache / LossKwargs, gone in
5.x): run with .venv-st (torch 2.13.0, transformers 4.53.3).
Copied so the CPU checks and the G4 run use the same code.
