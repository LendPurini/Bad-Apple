"""Generates the dense, fake source-code composition shown on the start screen."""
from __future__ import annotations

import re

import numpy as np

KEYWORDS = {
    "def", "return", "for", "while", "if", "else", "elif", "class", "import", "from", "in",
    "struct", "static", "void", "const", "int", "uint32_t", "float", "unsigned", "yield",
    "lambda", "async", "await", "match", "case", "try", "except", "finally", "with", "as",
    "fn", "let", "mut", "impl", "pub", "match", "enum", "switch", "break", "continue",
}
NAMES = ["frame", "pixel", "buf", "ptr", "ctx", "mask", "idx", "node", "tmp", "acc", "particle",
         "vec", "ring", "state", "kernel", "queue", "stride", "offset", "chunk", "token", "heap",
         "cache", "pivot", "delta", "phase", "lane", "block", "tile", "scan", "hash", "slot"]
FUNCS = ["render", "update", "decode", "resolve", "blend", "reduce", "lerp", "flush", "alloc",
         "rewrite", "dispatch", "compile", "eval_step", "transform", "relax", "mutate", "emit"]
OPS = ["+", "-", "*", "/", "%", "^", "&", "|", "<<", ">>", "==", "!=", "<=", ">=", "&&", "||", "->", "=>"]


def _ident(rng) -> str:
    n = NAMES[rng.integers(len(NAMES))]
    return n if rng.random() < 0.5 else f"{n}_{rng.integers(0, 64)}"


def _expr(rng, depth=0) -> str:
    r = rng.random()
    if depth > 1 or r < 0.3:
        return _ident(rng) if rng.random() < 0.6 else (hex(int(rng.integers(0, 65535))) if rng.random() < 0.5 else str(int(rng.integers(0, 4096))))
    if r < 0.55:
        return f"{_expr(rng, depth + 1)} {OPS[rng.integers(len(OPS))]} {_expr(rng, depth + 1)}"
    if r < 0.75:
        return f"{FUNCS[rng.integers(len(FUNCS))]}({_expr(rng, depth + 1)}, {_expr(rng, depth + 1)})"
    if r < 0.88:
        return f"{_ident(rng)}[{_expr(rng, depth + 1)}]"
    return f"({_expr(rng, depth + 1)})"


def _statement(rng) -> str:
    r = rng.random()
    if r < 0.18:
        return f"def {FUNCS[rng.integers(len(FUNCS))]}_{rng.integers(0, 99)}({_ident(rng)}, {_ident(rng)}):"
    if r < 0.32:
        return f"for {_ident(rng)} in range({_expr(rng, 1)}, {_expr(rng, 1)}):"
    if r < 0.42:
        return f"if ({_expr(rng)}) {{ return {_expr(rng, 1)}; }}"
    if r < 0.52:
        return f"while ({_ident(rng)} {OPS[rng.integers(len(OPS))]} {_expr(rng, 1)}) {{"
    if r < 0.60:
        return f"// {_ident(rng)} {_ident(rng)} 0x{rng.integers(0, 0xFFFFFF):06X}"
    if r < 0.66:
        return f"struct {_ident(rng).title()} {{ uint32_t {_ident(rng)}[{rng.integers(1, 64)}]; }};"
    if r < 0.72:
        return f"#define {_ident(rng).upper()} (0x{rng.integers(0, 0xFFFF):04X} << {rng.integers(0, 16)})"
    return f"{_ident(rng)} = {_expr(rng)};"


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|0x[0-9A-Fa-f]+|\d+|\s+|.")


def generate(width: int, height: int, seed: int = 7):
    """Return (chars[H,W] of codepoints, mix[H,W] 0=cyan..1=white, bright[H,W])."""
    rng = np.random.default_rng(seed)
    chars = np.full((height, width), 32, dtype=np.uint32)
    mix = np.zeros((height, width), dtype=np.float32)
    bright = np.zeros((height, width), dtype=np.float32)
    indent = 0
    for y in range(height):
        line = " " * (2 * indent)
        while len(line) < width:
            line += _statement(rng) + ("  " if rng.random() < 0.7 else " ")
            if len(line) < width * 0.5 and rng.random() < 0.15:
                break
        if rng.random() < 0.18:
            indent = max(0, min(5, indent + int(rng.choice([-1, 1]))))
        line = line[:width]
        x = 0
        for tok in _TOKEN.findall(line):
            if tok.strip() == "":
                x += len(tok)
                continue
            if tok in KEYWORDS or tok[0].isdigit():
                m, b = 1.0, rng.uniform(0.8, 1.0)
            elif tok[0].isalpha() or tok[0] == "_":
                m, b = 0.0, rng.uniform(0.6, 0.95)
            else:
                m, b = float(rng.random() < 0.25), rng.uniform(0.45, 0.8)
            for ch in tok:
                if x < width:
                    chars[y, x] = ord(ch)
                    mix[y, x] = m
                    bright[y, x] = np.clip(b + rng.uniform(-0.12, 0.12), 0.35, 1.0)
                x += 1
    return chars, mix, bright
