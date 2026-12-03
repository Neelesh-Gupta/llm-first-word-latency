"""Check the calculator three ways: against brute-force operation counts, against the numbers the post prints,
and by breaking its formulas on purpose to make sure these checks notice.

  python checks/check_formulas_and_post_numbers.py
"""
import contextlib
import io
import os
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message=".*non-interactive.*")
main = Path(__file__).parent.parent / "llm_first_word_latency.py"
code = "\n".join(line for line in main.read_text(encoding="utf-8").splitlines() if not line.startswith("%"))


def run_calculator(source: str) -> dict:
    """Run the calculator in a temporary folder, so the plot it saves stays out of the repo."""
    g: dict = {}
    start = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        os.chdir(tmp)
        try:
            exec(compile(source, "calculator", "exec"), g)
        finally:
            os.chdir(start)
            g["plt"].close("all")
    return g


def count_matmul(a: int, b: int, c: int) -> int:
    """Multiplies plus adds in an (a x b) times (b x c) product, counted one output entry at a time."""
    ops = 0
    for _ in range(a):
        for _ in range(c):
            ops += b + b                # b multiplies, b adds (the last one adds onto zero)
    return ops


def run_checks(g: dict, show: bool) -> int:
    failed = 0

    def check(name: str, got: float, want: float, tolerance: float) -> None:
        nonlocal failed
        ok = abs(got - want) <= tolerance * abs(want)
        failed += not ok
        if show:
            print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got:.4g}, expected {want:.4g} (within {100*tolerance:g}%)")

    if show:
        print("-- formulas against brute-force counting")
    d, L = 16, 3
    for N in (50, 200):
        full = L * (count_matmul(N, d, N) + count_matmul(N, N, d))
        causal = L * sum(2 * d * t + 2 * d * t for t in range(1, N + 1))     # row t scores t tokens, then mixes t values
        check(f"attention, masked half computed, N={N}", g["prefill_attention_flops"](N, d, L, False), full, 1e-9)
        check(f"attention, masked half skipped, N={N}", g["prefill_attention_flops"](N, d, L), causal, 0.025)
    check("linear layers, 40 tokens through a 16 x 16 weight", g["linear_flops"](16 * 16, 40), count_matmul(40, 16, 16), 1e-9)
    small = dict(P=1.0, d=16, L=3, heads=4, kv_heads=2)
    stored = sum(2 for _ in range(3) for _ in "KV" for _ in range(7) for _ in range(2) for _ in range(4))   # 2 bytes each
    check("KV cache bytes for 7 tokens", g["kv_bytes"](small, 7, 2), stored, 1e-9)

    if show:
        print("-- results against the numbers printed in the post")
    check("first-word wait, s", g["ttft"], 0.56, 0.01)
    check("per prompt token, ms", 1e3 * g["per_prompt_token"], 0.14, 0.01)
    check("per answer token, ms", 1e3 * g["tpot"], 21, 0.01)
    check("answer tokens per second", 1 / g["tpot"], 48, 0.01)
    check("ratio", g["tpot"] / g["per_prompt_token"], 150, 0.01)
    check("ridge point, FLOP/byte", g["ridge"], 295, 0.01)
    check("attention FLOPs", g["attention"], 2.1e13, 0.01)
    check("linear FLOPs", g["linear"], 5.6e14, 0.01)
    check("crossover, tokens", g["cross_skip"], 107_000, 0.01)
    check("crossover with masked half, tokens", g["cross_full"], 53_000, 0.01)
    check("1,500 hidden tokens, s", 1_500 * g["tpot"], 31, 0.02)
    return failed


failed = run_checks(run_calculator(code), show=True)

print("-- break a formula on purpose: these checks must notice")
BREAKS = {
    "one FLOP per weight, not two": ("return 2 * P * tokens", "return 1 * P * tokens"),
    "attention twice too big": ("(2 if skip_masked else 4)", "(4 if skip_masked else 8)"),
    "KV cache counts keys only": ("return 2 * c[\"L\"] * kv_heads", "return 1 * c[\"L\"] * kv_heads"),
    "bandwidth 10% too high": ("3.35e12", "3.685e12"),
    "sparse peak speed used": ("989e12", "1979e12"),
}
for name, (old, new) in BREAKS.items():
    if code.count(old) != 1:
        failed += 1
        print(f"FAIL {name}: the line to break was found {code.count(old)} times, so nothing was tested")
        continue
    noticed = run_checks(run_calculator(code.replace(old, new)), show=False)
    failed += not noticed
    print(f"{'ok  ' if noticed else 'FAIL'} {name}: {f'caught by {noticed} checks' if noticed else 'missed'}")

print(f"\n{'all checks passed' if not failed else f'{failed} checks failed'}")
raise SystemExit(bool(failed))
