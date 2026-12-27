"""Prizma-MemCore: count-based non-parametric memory + small residual neural core.

Thesis under test: a dense Transformer spends gradient compute memorising surface statistics that a
one-pass, backprop-free count memory (RAM, O(1) lookups) stores almost for free. Give the core that
memory as an input feature and as a logit prior, and it only has to learn the residual.
"""
