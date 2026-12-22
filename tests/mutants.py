"""Deliberately broken variants of the model.

A good equivalence test PASSES on the real model and FAILS under every mutant here.
Used by tests/check_mutants.py. Each mutant is a context manager that patches the
model and restores it on exit.
"""
import contextlib

from nanoqwen import qwen3


@contextlib.contextmanager
def decode_ignores_position_offset():
    """Bug: the attention layer always applies RoPE as if the token were at position 0."""
    orig = qwen3.CausalSelfAttention.forward

    def forward(self, x, past_key_values=None, use_cache=False, position_offset=0):
        return orig(self, x, past_key_values=past_key_values, use_cache=use_cache, position_offset=0)

    qwen3.CausalSelfAttention.forward = forward
    try:
        yield
    finally:
        qwen3.CausalSelfAttention.forward = orig


@contextlib.contextmanager
def decode_forgets_cache():
    """Bug: the attention layer ignores the cached keys/values it is handed."""
    orig = qwen3.CausalSelfAttention.forward

    def forward(self, x, past_key_values=None, use_cache=False, position_offset=0):
        return orig(self, x, past_key_values=None, use_cache=use_cache, position_offset=position_offset)

    qwen3.CausalSelfAttention.forward = forward
    try:
        yield
    finally:
        qwen3.CausalSelfAttention.forward = orig


ALL = ["decode_ignores_position_offset", "decode_forgets_cache"]
