import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
CI_TABLE = FIXTURES / "ci_data" / "shieldmap_crystals.parquet"


def pytest_collection_modifyitems(config, items):
    net = os.environ.get("SHIELDMAP_NETWORK_TESTS") == "1"
    full = bool(os.environ.get("SHIELDMAP_DATA_DIR"))
    for it in items:
        if "network" in it.keywords and not net:
            it.add_marker(pytest.mark.skip(reason="network test (set SHIELDMAP_NETWORK_TESTS=1)"))
        if "fulldata" in it.keywords and not full:
            it.add_marker(pytest.mark.skip(reason="needs the full crystals table (set SHIELDMAP_DATA_DIR)"))


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path_factory, monkeypatch):
    """Tests never touch the user's cache unless SHIELDMAP_CACHE_DIR is set explicitly."""
    if not os.environ.get("SHIELDMAP_CACHE_DIR"):
        monkeypatch.setenv("SHIELDMAP_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "cache"))


@pytest.fixture(scope="session")
def ci_table() -> pd.DataFrame:
    return pd.read_parquet(CI_TABLE)


@pytest.fixture(scope="session")
def full_table() -> pd.DataFrame:
    d = os.environ.get("SHIELDMAP_DATA_DIR")
    if not d:
        pytest.skip("needs the full crystals table (set SHIELDMAP_DATA_DIR)")
    return pd.read_parquet(Path(d) / "shieldmap_crystals.parquet")


@pytest.fixture(params=["ci", "full"])
def table(request) -> pd.DataFrame:
    if request.param == "ci":
        return request.getfixturevalue("ci_table")
    return request.getfixturevalue("full_table")


class FakeXcom:
    """Synthetic element cross sections (no NIST data): mu/rho = a_Z (E/100 keV)^-1.5 + 0.05 + 0.001 Z."""

    def mu_rho(self, z, energy_keV, coherent=True):
        e = np.atleast_1d(np.asarray(energy_keV, dtype=float))
        return (1e-3 * z ** 1.3) * (e / 100.0) ** -1.5 + 0.05 + 0.001 * z + (0.002 if coherent else 0.0)

    def compound_mu_rho(self, w, energy_keV, coherent=True):
        e = np.atleast_1d(np.asarray(energy_keV, dtype=float))
        out = np.zeros(e.size)
        for z in np.flatnonzero(w) + 1:
            out += w[z - 1] * self.mu_rho(int(z), e, coherent)
        return out


FAKE_AIR = (np.geomspace(3.2029, 20000.0, 60), np.geomspace(150.0, 0.02, 60))


@pytest.fixture
def fake_xcom():
    return FakeXcom()


@pytest.fixture
def fake_air():
    return FAKE_AIR
