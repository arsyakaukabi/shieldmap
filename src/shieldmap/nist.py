"""NIST reference data, fetched from NIST when needed (not redistributed with shieldmap).

Two NIST Standard Reference Databases are used:

* XCOM (SRD 8), the standalone XCOM 3.1 distribution ``XCOM.tar.gz``: element photon cross sections, evaluated by
  the port of the XCOM program in :mod:`shieldmap.xcom`.
* SRD 126, the table of dry air (near sea level): mass energy-absorption coefficients for the air-kerma weighting of
  polyenergetic sources.

NIST states that its Standard Reference Data are copyright of the U.S. Secretary of Commerce and may not be
reproduced without permission, so shieldmap downloads them from NIST, checks them against the SHA-256 of the files
used for the map, and keeps them in the local cache (:func:`shieldmap._cache.cache_dir`). The terms are shown
when the data are downloaded.
"""
from __future__ import annotations

import hashlib
import re
import sys
import tarfile
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from shieldmap._cache import cache_dir, download, sha256_file

XCOM_URL = "https://physics.nist.gov/PhysRefData/Xcom/XCOM.tar.gz"
XCOM_SHA256 = "b2bdd0608bbece4809a337b7264c85b7997f608a1f8e2181ce5201421efcc0de"
AIR_URL = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/air.html"
# SHA-256 of the page text with <script> blocks removed and whitespace collapsed (the server injects a per-request
# script, so the raw bytes change between downloads of an unchanged table)
AIR_CONTENT_SHA256 = "9bcaf4cf0ff4c9de9272d8b36238db85e0715ed25312589210ab927b4f910bc0"
AR_K_EDGE_KEV = 3.2029

TERMS = """\
shieldmap: downloading NIST Standard Reference Data (it is not redistributed with shieldmap).
  XCOM: Photon Cross Sections Database (NIST SRD 8), https://doi.org/10.18434/T48G6X
  X-Ray Mass Attenuation Coefficients (NIST SRD 126), https://doi.org/10.18434/T4D01F
These data are (c) U.S. Secretary of Commerce on behalf of the United States of America; NIST Standard Reference
Data may not be reproduced, stored or transmitted without permission (https://www.nist.gov/srd/public-law,
https://www.nist.gov/open/license). NIST is the source of these data. The files are kept for your own use in
{cache}.
"""

_shown = False


class NistDataError(RuntimeError):
    pass


def _show_terms() -> None:
    global _shown
    if not _shown:
        sys.stderr.write(TERMS.format(cache=nist_dir()))
        _shown = True


def nist_dir() -> Path:
    p = cache_dir() / "nist"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------------- XCOM
def xcom_dir(download_if_missing: bool = True) -> Path:
    """Directory holding the 100 XCOM element files MDATX3.001 ... MDATX3.100."""
    d = nist_dir() / "xcom"
    if (d / "MDATX3.100").exists():
        return d
    tar = nist_dir() / "XCOM.tar.gz"
    if not tar.exists() or sha256_file(tar) != XCOM_SHA256:
        if not download_if_missing:
            raise NistDataError(f"XCOM data not in the cache ({d}); allow the download from {XCOM_URL}")
        _show_terms()
        download(XCOM_URL, tar)
        got = sha256_file(tar)
        if got != XCOM_SHA256:
            tar.unlink()
            raise NistDataError(f"XCOM.tar.gz from NIST has SHA-256 {got}, expected {XCOM_SHA256}: the "
                                "distribution has changed and the cross sections may differ from the map")
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar, "r:gz") as tf:
        for m in tf.getmembers():
            name = Path(m.name).name
            if m.isfile() and "/.rsrc/" not in m.name and re.fullmatch(r"MDATX3\.\d{3}", name):
                f = tf.extractfile(m)
                (d / name).write_bytes(f.read())
    if not (d / "MDATX3.100").exists():
        raise NistDataError("XCOM.tar.gz does not contain the element files MDATX3.001-100")
    return d


# ------------------------------------------------------------------------------------------------- SRD 126 air
def html_content_sha256(raw: bytes) -> str:
    t = raw.decode("latin-1")
    t = re.sub(r"(?is)<script\b.*?</script>", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return hashlib.sha256(t.encode("latin-1")).hexdigest()


_SCI = re.compile(r"^\d\.\d+E[+-]\d\d$")
_PRE_ROW = re.compile(r"^\s*(.*?)\s*(\d\.\d+E[+-]\d\d)\s+(\d\.\d+E[+-]\d\d)\s+(\d\.\d+E[+-]\d\d)\s*$")


class _TableParser(HTMLParser):
    """<tr>/<td> rows and <pre> blocks of an SRD 126 page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.pre: list[str] = []
        self._stack: list[list[list[str]]] = []
        self._in = {"pre": 0, "script": 0}
        self._pre_buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._in:
            self._in[tag] += 1
            if tag == "pre":
                self._pre_buf = []
        if tag == "tr":
            self._stack.append([])
        elif tag in ("td", "th") and self._stack:
            self._stack[-1].append([])
        elif tag == "br":
            self._data(" ")

    def handle_endtag(self, tag):
        if tag in self._in and self._in[tag]:
            self._in[tag] -= 1
            if tag == "pre":
                self.pre.append("".join(self._pre_buf))
        if tag == "tr" and self._stack:
            row = self._stack.pop()
            self.rows.append([re.sub(r"\s+", " ", "".join(c)).strip() for c in row])

    def _data(self, data):
        if self._stack and self._stack[-1]:
            self._stack[-1][-1].append(data)

    def handle_data(self, data):
        if self._in["script"]:
            return
        if self._in["pre"]:
            self._pre_buf.append(data)
        self._data(data)


def parse_air_page(raw: bytes) -> list[dict]:
    """Rows (energy_keV, mu_rho, muen_rho, edge label) of the SRD 126 air page; the HTML table is cross-checked
    against the ASCII version on the same page."""
    p = _TableParser()
    p.feed(raw.decode("latin-1"))
    p.close()
    table = []
    for cells in p.rows:
        cells = [c for c in cells if c]
        if len(cells) == 3 and all(_SCI.match(c) for c in cells):
            table.append(("", *cells))
        elif len(cells) == 4 and all(_SCI.match(c) for c in cells[1:]) and not _SCI.match(cells[0]):
            table.append((cells[0], *cells[1:]))
    ascii_rows = []
    for block in p.pre:
        for line in block.splitlines():
            m = _PRE_ROW.match(line)
            if m:
                ascii_rows.append((re.sub(r"\s+", " ", m.group(1)).strip(), *m.group(2, 3, 4)))
    if not table or table != ascii_rows:
        raise NistDataError("SRD 126 air page: coefficient table not found or HTML and ASCII tables disagree")
    return [{"energy_keV": float(Decimal(e) * 1000), "mu_rho": float(mu), "muen_rho": float(muen),
             "edge": lab or None} for lab, e, mu, muen in table]


def air_table(download_if_missing: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(energy_keV, muen_rho cm2/g) of dry air above the Ar K edge, ascending (SRD 126)."""
    page = nist_dir() / "srd126_air.html"
    if not page.exists() or html_content_sha256(page.read_bytes()) != AIR_CONTENT_SHA256:
        if not download_if_missing:
            raise NistDataError(f"SRD 126 air table not in the cache ({page}); allow the download from {AIR_URL}")
        _show_terms()
        download(AIR_URL, page)
        got = html_content_sha256(page.read_bytes())
        if got != AIR_CONTENT_SHA256:
            page.unlink()
            raise NistDataError(f"SRD 126 air page content has SHA-256 {got}, expected {AIR_CONTENT_SHA256}")
    rows = parse_air_page(page.read_bytes())
    e = np.array([r["energy_keV"] for r in rows])
    muen = np.array([r["muen_rho"] for r in rows])
    above = e > AR_K_EDGE_KEV * (1 + 1e-6)
    at_edge = np.where(np.isclose(e, AR_K_EDGE_KEV, rtol=1e-6))[0]
    if at_edge.size:
        above[at_edge[-1]] = True                    # the above-edge row at the edge itself
    e, muen = e[above], muen[above]
    o = np.argsort(e, kind="stable")
    return e[o], muen[o]
