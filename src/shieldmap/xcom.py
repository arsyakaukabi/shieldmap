"""Element photon cross sections from NIST XCOM, evaluated with XCOM's own interpolation.

The data are the element files ``MDATX3.nnn`` of the standalone XCOM 3.1 distribution (Berger and Hubbell, 1999),
downloaded from NIST when needed (:mod:`shieldmap.nist`). Each file holds partial cross sections (b/atom) on XCOM's
standard energy grid plus edge points, the edge energies, and photoabsorption tables for every inter-edge segment
below the K edge.

The evaluation is a line-by-line port of ``XCOM.f`` (main program, labels 220-600, and the subroutines
SCOF/BSPOL/BLIN), so values between tabulated energies are those the XCOM program itself prints (see NOTICE):

* coherent, incoherent:     natural cubic spline in (ln E, ln sigma) over the edge-deduplicated list
* pair (nuclear/electron):  natural cubic spline in ln E of ln[sigma / ((E - E_th)/E)^3], with XCOM's three-point
                            threshold extrapolation; sigma = 0 at or below threshold
* photoabsorption, E >= K:  natural cubic spline in (ln E, ln sigma) over the points at or above K
* photoabsorption, E < K:   linear interpolation in (ln E, ln sigma) in the segment table that contains E

Conversion b/atom -> cm2/g uses AVOG = 0.60221367 (XCOM.f) and the atomic masses of :mod:`shieldmap.elements`, the
masses behind the mass fractions, so that sum_i w_i (mu/rho)_i = N_A sum_i n_i sigma_i / sum_i n_i A_i per atom.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from shieldmap import elements

AVOG = 0.60221367            # 1e24 mol^-1 (barn -> cm2 folded in), XCOM.f DATA statement
EPAIR1 = 1.022007e6          # eV, pair production threshold in the nuclear field (XCOM.f)
EPAIR2 = 2.044014e6          # eV, threshold in the electron field (triplet)
PARTIALS = ("coh", "incoh", "pe", "pair_nuc", "pair_el")


@dataclass
class XcomElement:
    Z: int
    atwt_file: float
    mass: float                                  # atomic mass used for b/atom → cm²/g (pymatgen)
    e: np.ndarray                                # eV, full list incl. both sides of each edge
    coh: np.ndarray
    incoh: np.ndarray
    pe: np.ndarray
    pair_nuc: np.ndarray
    pair_el: np.ndarray
    edge_labels: list[str] = field(default_factory=list)   # descending energy (file order, K edge leading)
    edge_energies: np.ndarray = field(default_factory=lambda: np.zeros(0))  # eV, descending
    edge_index: list[int] = field(default_factory=list)    # 0-based index of above-edge point
    seg_e: list[np.ndarray] = field(default_factory=list)  # eV; seg k covers [edge_asc[k-1], edge_asc[k])
    seg_pe: list[np.ndarray] = field(default_factory=list)

    # -- construction ------------------------------------------------------------------------
    @classmethod
    def from_file(cls, path: Path, masses: np.ndarray) -> "XcomElement":
        text = path.read_text(encoding="latin-1")
        # MDATX3.042 ends with a DOS end-of-file byte (Ctrl-Z) that the Fortran reader never reaches
        text = text.rstrip().rstrip("\x1a")
        if "\x1a" in text:
            raise ValueError(f"{path.name}: unexpected Ctrl-Z inside the data")
        tok = text.split()
        pos = 0

        def take(n, conv=float):
            nonlocal pos
            out = [conv(t) for t in tok[pos:pos + n]]
            pos += n
            return out

        z = int(tok[0]); atwt_file = float(tok[1]); pos = 2
        maxedg, maxe = take(2, int)
        idg_file, labels, edgen_file = [], [], []
        if maxedg > 0:
            idg_file = take(maxedg, int)          # file order: K edge leading (descending energy)
            labels = take(maxedg, str)            # file order: K, L1, ...
            edgen_file = take(maxedg)             # eV, descending
        e = np.array(take(maxe))
        coh, incoh, pe, pn, pel = (np.array(take(maxe)) for _ in range(5))
        seg_e, seg_pe = [], []
        if maxedg > 0:
            (lax,) = take(1, int)
            kmx = take(lax, int)
            eng = [np.array(take(k)) * 1.0e6 for k in kmx]      # MeV → eV
            phc = [np.array(take(k)) for k in kmx]
            seg_e, seg_pe = eng, phc
            if lax != maxedg:
                raise ValueError(f"Z={z}: LAX={lax} != MAXEDG={maxedg}")
        if pos != len(tok):
            raise ValueError(f"Z={z}: {len(tok) - pos} unparsed tokens in {path.name}")
        if not np.all(np.diff(e) >= 0):
            raise ValueError(f"Z={z}: energies not ascending")
        el = cls(Z=z, atwt_file=atwt_file, mass=float(masses[z - 1]),
                 e=e, coh=coh, incoh=incoh,
                 pe=pe, pair_nuc=pn, pair_el=pel, edge_labels=labels,
                 edge_energies=np.array(edgen_file, dtype=float),
                 edge_index=[i - 1 for i in idg_file], seg_e=seg_e, seg_pe=seg_pe)
        el._prepare()
        return el

    # -- XCOM preprocessing (XCOM.f labels 310–437) -------------------------------------------
    def _prepare(self) -> None:
        below = {i - 1 for i in self.edge_index}           # below-edge duplicates are dropped
        keep = np.array([m not in below for m in range(self.e.size)])
        e = self.e[keep].copy()
        for name in ("coh", "incoh", "pe", "pair_nuc", "pair_el"):
            setattr(self, f"_{name}", getattr(self, name)[keep].copy())
        # XCOM overwrites the two threshold nodes of the standard grid with exact thresholds
        # (E(51) = EPAIR2, E(55) = EPAIR1 after reversal); this also shifts the spline knots.
        i1 = int(np.argmin(np.abs(e - 1.022e6))); i2 = int(np.argmin(np.abs(e - 2.044e6)))
        if not (np.isclose(e[i1], 1.022e6) and np.isclose(e[i2], 2.044e6)):
            raise ValueError(f"Z={self.Z}: threshold nodes not found")
        if e.size - i1 != 55 or e.size - i2 != 51:
            raise ValueError(f"Z={self.Z}: unexpected position of threshold nodes")
        e[i1] = EPAIR1; e[i2] = EPAIR2
        self._e = e
        le = np.log(e)
        self._sp_coh = CubicSpline(le, np.log(self._coh), bc_type="natural")
        self._sp_incoh = CubicSpline(le, np.log(self._incoh), bc_type="natural")

        # pair production: transformed quantity on the points above threshold + extrapolated node
        def pair_spline(sig, i_th, e_th, n_above):
            idx = np.arange(i_th + 1, e.size)
            if idx.size != n_above:
                raise ValueError(f"Z={self.Z}: {idx.size} points above {e_th} eV, expected {n_above}")
            term = (e[idx] - e_th) / e[idx]
            pr = np.log(sig[idx] / term ** 3)                     # ascending energy
            # XCOM (descending order): PR(N+1) = 3.006275 PR(N) - 2.577757 PR(N-1) + 0.571482 PR(N-2)
            # where PR(N) is the lowest-energy point above threshold.
            pr_th = 3.006275 * pr[0] - 2.577757 * pr[1] + 0.571482 * pr[2]
            return CubicSpline(np.concatenate([[np.log(e_th)], le[idx]]),
                               np.concatenate([[pr_th], pr]), bc_type="natural")

        self._sp_pn = pair_spline(self._pair_nuc, i1, EPAIR1, 54)
        self._sp_pe_el = pair_spline(self._pair_el, i2, EPAIR2, 50)

        if self.edge_labels:
            k_above = self.edge_index[0]                         # file order: K edge leading
            # number of points at/above the K edge in the deduplicated list (MAXK in XCOM.f)
            n_k = int(np.sum(keep[k_above:]))
            self._sp_pe_hi = CubicSpline(le[-n_k:], np.log(self._pe[-n_k:]), bc_type="natural")
            self._ecut = float(self.edge_energies[0])            # K-edge energy (eV)
            self._edges_asc = self.edge_energies[::-1].copy()    # EDGEN(1..MAXEDG)
            self._seg_le = [np.log(s) for s in self.seg_e]
            self._seg_lp = [np.log(p) for p in self.seg_pe]
        else:
            self._sp_pe_hi = CubicSpline(le, np.log(self._pe), bc_type="natural")
            self._ecut = 0.0

    # -- evaluation ---------------------------------------------------------------------------
    def cross_sections_b(self, e_ev: np.ndarray) -> dict[str, np.ndarray]:
        """Partial cross sections (b/atom) at energies e_ev (eV)."""
        e_ev = np.atleast_1d(np.asarray(e_ev, dtype=float))
        le = np.log(e_ev)
        out = {"coh": np.exp(self._sp_coh(le)), "incoh": np.exp(self._sp_incoh(le))}
        pn = np.zeros_like(e_ev); pel = np.zeros_like(e_ev)
        m1 = e_ev > EPAIR1
        pn[m1] = ((e_ev[m1] - EPAIR1) / e_ev[m1]) ** 3 * np.exp(self._sp_pn(le[m1]))
        m2 = e_ev > EPAIR2
        pel[m2] = ((e_ev[m2] - EPAIR2) / e_ev[m2]) ** 3 * np.exp(self._sp_pe_el(le[m2]))
        out["pair_nuc"], out["pair_el"] = pn, pel
        pe = np.empty_like(e_ev)
        hi = e_ev >= self._ecut
        pe[hi] = np.exp(self._sp_pe_hi(le[hi]))
        if (~hi).any():
            # IMP = smallest i with T < EDGEN(i)  (an energy equal to an edge goes above it)
            imp = np.searchsorted(self._edges_asc, e_ev[~hi], side="right")
            vals = np.empty(imp.size)
            for k in np.unique(imp):
                sel = imp == k
                vals[sel] = np.exp(_blin(le[~hi][sel], self._seg_le[k], self._seg_lp[k]))
            pe[~hi] = vals
        out["pe"] = pe
        return out

    def mu_rho(self, e_ev: np.ndarray) -> dict[str, np.ndarray]:
        """Partial and total mass attenuation coefficients (cm²/g)."""
        cs = self.cross_sections_b(e_ev)
        f = AVOG / self.mass
        out = {k: v * f for k, v in cs.items()}
        out["total_wocoh"] = out["incoh"] + out["pe"] + out["pair_nuc"] + out["pair_el"]
        out["total_wcoh"] = out["total_wocoh"] + out["coh"]
        return out

    def edges_keV(self) -> list[tuple[str, float]]:
        return [(lab, en / 1000.0) for lab, en in zip(self.edge_labels, self.edge_energies)]


def _blin(s: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """XCOM BLIN: piecewise-linear interpolation with end-interval extrapolation (x ascending)."""
    if x.size < 2:
        raise ValueError("segment with fewer than 2 points")
    j = np.clip(np.searchsorted(x, s, side="right") - 1, 0, x.size - 2)
    return y[j] + (s - x[j]) * (y[j + 1] - y[j]) / (x[j + 1] - x[j])



class XcomTable:
    """Element mass attenuation coefficients from the XCOM element files in ``directory`` (loaded lazily).

    ``directory`` defaults to the NIST download in the local cache (:func:`shieldmap.nist.xcom_dir`).
    """

    def __init__(self, directory: Path | None = None):
        self._dir = Path(directory) if directory is not None else None
        self._els: dict[int, XcomElement] = {}
        self._masses = elements.atomic_masses()

    def element(self, z: int) -> XcomElement:
        if z not in self._els:
            if self._dir is None:
                from shieldmap import nist
                self._dir = nist.xcom_dir()
            el = XcomElement.from_file(self._dir / f"MDATX3.{z:03d}", self._masses)
            if el.Z != z:
                raise ValueError(f"MDATX3.{z:03d} holds Z={el.Z}")
            self._els[z] = el
        return self._els[z]

    def mu_rho(self, z: int, energy_keV, coherent: bool = True) -> np.ndarray:
        """Total mass attenuation coefficient (cm2/g) of element z at the energies (keV)."""
        r = self.element(z).mu_rho(np.asarray(energy_keV, dtype=float) * 1000.0)
        return r["total_wcoh" if coherent else "total_wocoh"]

    def partials(self, z: int, energy_keV) -> dict[str, np.ndarray]:
        """Partial mass attenuation coefficients (cm2/g): coh, incoh, pe, pair_nuc, pair_el and the totals."""
        return self.element(z).mu_rho(np.asarray(energy_keV, dtype=float) * 1000.0)

    def compound_mu_rho(self, mass_fractions: np.ndarray, energy_keV, coherent: bool = True) -> np.ndarray:
        """Mixture rule sum_i w_i (mu/rho)_i at the energies (keV) for one mass-fraction vector (100,)."""
        e = np.atleast_1d(np.asarray(energy_keV, dtype=float))
        out = np.zeros(e.size)
        for z in np.flatnonzero(mass_fractions) + 1:
            out += mass_fractions[z - 1] * self.mu_rho(int(z), e, coherent)
        return out
