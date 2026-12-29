"""Exercise (c): plain min/max group quantisation, and what the group size buys.

Write ``quantize_minmax``: for each group of ``group`` weights along a row,
b = min, s = (max - min) / (2^bits - 1), q = round((w - b) / s), w' = q * s + b.
Count bits per weight with a 16-bit scale and a 16-bit bias per group.

Predict before you run: halving the group from 64 to 32 costs how many extra
bits per weight? Will 3-bit with groups of 16 beat 4-bit with groups of 128,
at a higher or a lower cost? Fill in the ``# TODO(you):`` lines, then:

    uv run python ../exercises/exercise_c_group_quant.py
    CHECK=exercises uv run pytest tests/test_solutions.py -k quant -v
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

import common  # noqa: F401  (sets the MPS guard before torch)
import torch

GROUPS = (16, 32, 64, 128)


def quantize_minmax(W: torch.Tensor, bits: int, group: int) -> tuple[torch.Tensor, float]:
    """Affine quantisation per group of `group` weights along each row.

    b = min, s = (max - min) / (2^bits - 1), q = round((w - b) / s), w' = q * s + b.
    Returns (w', bits per weight), counting a 16-bit scale and a 16-bit bias per group.
    """
    out, d_in = W.shape
    Wg = W.reshape(out, d_in // group, group)
    # TODO(you): lo and hi per group (amin, amax over the last dim, keepdim);
    # s from them (clamp_min(1e-12) avoids a division by zero); q; rebuild w'.
    # Return (w' reshaped to (out, d_in), bits per weight).
    raise NotImplementedError("exercise_c_group_quant.py: quantize_minmax is not written yet")


def rel_error(W: torch.Tensor, W_hat: torch.Tensor) -> float:
    return float((W_hat - W).norm() / W.norm())


def main() -> None:
    from compress import quantize_affine
    from tiny_gpt import load_tiny_gpt

    model, _ = load_tiny_gpt("cpu")
    W = model.blocks[1].mlp.fc.weight.detach()          # (512, 128)
    print(f"blocks[1].mlp.fc.weight {tuple(W.shape)}")
    for bits in (4, 3):
        for g in GROUPS:
            W_hat, bpw = quantize_minmax(W, bits, g)
            print(f"  {bits}-bit, group {g:3d}: {bpw:.2f} bits per weight, relative error {rel_error(W, W_hat):.4f}")
    mlx_rule = quantize_affine(W, 4, 64)[0]
    print(f"  MLX's rule, 4-bit group 64: relative error {rel_error(W, mlx_rule):.4f}")


if __name__ == "__main__":
    main()
