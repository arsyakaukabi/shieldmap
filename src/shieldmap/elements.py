"""Elements and chemical formulas.

Atomic masses are the IUPAC standard atomic weights as distributed with pymatgen (the masses behind the mass
fractions and the Materials Project densities of the map); they are packaged in ``package_data/elements.csv``.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from importlib import resources

import numpy as np

Z_MAX = 100


@lru_cache(maxsize=1)
def _table() -> dict:
    rows = []
    with resources.files("shieldmap").joinpath("package_data/elements.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    sym = [r["symbol"] for r in rows]
    return {
        "symbol": sym,
        "z_of": {s: i + 1 for i, s in enumerate(sym)},
        "mass": np.array([float(r["atomic_mass_u"]) for r in rows]),
        "radioactive": {r["symbol"] for r in rows if r["is_radioactive"] == "True"},
        "noble_gas": {r["symbol"] for r in rows if r["is_noble_gas"] == "True"},
    }


def symbols() -> list[str]:
    return list(_table()["symbol"])


def atomic_number(symbol: str) -> int:
    try:
        return _table()["z_of"][symbol]
    except KeyError:
        raise ValueError(f"unknown element symbol {symbol!r}") from None


def atomic_masses() -> np.ndarray:
    """Atomic masses (u) for Z = 1-100; index 0 is hydrogen."""
    return _table()["mass"].copy()


def radioactive_elements() -> frozenset[str]:
    """Elements without a stable isotope (Tc, Pm and Z >= 84)."""
    return frozenset(_table()["radioactive"])


def noble_gases() -> frozenset[str]:
    return frozenset(_table()["noble_gas"])


_TOKEN = re.compile(r"([A-Z][a-z]?|\(|\)|\[|\]|\d+(?:\.\d+)?|[·*.+])")


def parse_formula(formula: str) -> dict[str, float]:
    """Atom counts of a chemical formula: 'Bi2O3', 'Ca(OH)2', 'CuSO4·5H2O', 'Fe0.95O' are all accepted."""
    s = formula.replace(" ", "")
    if not s:
        raise ValueError("empty formula")
    # hydrate-style parts: 'CuSO4·5H2O' or 'CuSO4*5H2O' -> CuSO4 + 5 H2O
    parts = re.split(r"[·*]", s)
    total: dict[str, float] = {}
    for part in parts:
        m = re.match(r"^(\d+(?:\.\d+)?)(?=[A-Z(\[])", part)
        mult = 1.0
        if m and len(parts) > 1:
            mult = float(m.group(1))
            part = part[m.end():]
        for el, n in _parse_group(part).items():
            total[el] = total.get(el, 0.0) + mult * n
    return total


def _parse_group(s: str) -> dict[str, float]:
    pos = 0
    toks = []
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m or m.group(0) in "·*.+":
            raise ValueError(f"cannot parse formula {s!r} at position {pos}")
        toks.append(m.group(0))
        pos = m.end()
    stack: list[dict[str, float]] = [{}]
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in "([":
            stack.append({})
            i += 1
            continue
        if t in ")]":
            if len(stack) == 1:
                raise ValueError(f"unbalanced brackets in {s!r}")
            grp = stack.pop()
            n = 1.0
            if i + 1 < len(toks) and toks[i + 1][0].isdigit():
                n = float(toks[i + 1])
                i += 1
            for el, c in grp.items():
                stack[-1][el] = stack[-1].get(el, 0.0) + c * n
            i += 1
            continue
        if t[0].isdigit():
            raise ValueError(f"misplaced number in {s!r}")
        atomic_number(t)
        n = 1.0
        if i + 1 < len(toks) and toks[i + 1][0].isdigit():
            n = float(toks[i + 1])
            i += 1
        stack[-1][t] = stack[-1].get(t, 0.0) + n
        i += 1
    if len(stack) != 1:
        raise ValueError(f"unbalanced brackets in {s!r}")
    out = {k: v for k, v in stack[0].items() if v > 0}
    if not out:
        raise ValueError(f"no element in formula {s!r}")
    return out


def mass_fractions(formula: str | dict[str, float]) -> np.ndarray:
    """Mass-fraction vector (100,) of a formula, index Z - 1."""
    counts = parse_formula(formula) if isinstance(formula, str) else dict(formula)
    m = atomic_masses()
    w = np.zeros(Z_MAX)
    for el, n in counts.items():
        w[atomic_number(el) - 1] += n * m[atomic_number(el) - 1]
    return w / w.sum()


def mass_fractions_from_composition(elements: list[str], amounts: list[float]) -> np.ndarray:
    return mass_fractions(dict(zip(elements, amounts)))
