"""Command line: shieldmap attenuation | query | price | build."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from shieldmap import __version__

BASES = ("thickness", "mass_thickness")


def _source_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", help="Cs-137, Co-60, RQR5, RQR6, RQR8, RQR9 (12 degree anode; RQR6_th16 for "
                                    "another angle) or an energy such as '200 keV'")
    g.add_argument("--energy", type=float, metavar="KEV", help="single photon energy in keV")


def _map_args(p: argparse.ArgumentParser) -> None:
    _source_args(p)
    p.add_argument("--basis", choices=BASES, default="thickness")
    p.add_argument("--transmission", type=float, default=0.01,
                   help="target transmission (radionuclides and single energies; default 0.01)")
    p.add_argument("--pb-target-mm", type=float, default=None,
                   help="X-ray beams: target = transmission of this lead thickness (0.25, 0.35 or 0.50; default 0.35)")
    p.add_argument("--density", choices=("point", "mp"), default="point",
                   help="thickness basis: measured-density point (default) or Materials Project density")
    p.add_argument("--polymorphs", choices=("selected", "lowest_energy", "all"), default="selected")
    p.add_argument("--include-artefacts", action="store_true", help="do not screen likely database artefacts")
    p.add_argument("--hydrogen", choices=("auto", "exclude", "include"), default="auto",
                   help="hydrogen-containing crystals: 'auto' excludes them on the mass basis at >= 0.8 MeV")
    p.add_argument("--data-dir", default=None, help="folder with shieldmap_crystals.parquet "
                                                    "(default: SHIELDMAP_DATA_DIR, else download)")
    p.add_argument("--json", action="store_true", help="print JSON")


def _req_args(p: argparse.ArgumentParser, default_practical: bool) -> None:
    p.add_argument("--require", "-r", action="append", default=None, metavar="REQ",
                   help="requirement, repeatable: practical, non_radioactive, lead_free, stable, observed, "
                        "band_gap>=3.1, abundance>=1, exclude=W, fully_oxidised, icsd_entries>=3, no_hydrogen, "
                        "e_hull<=0.1" + (" (default: practical)" if default_practical else ""))


def _kw(a) -> dict:
    return dict(energy_keV=a.energy, transmission=a.transmission, pb_target_mm=a.pb_target_mm, density=a.density,
                polymorphs=a.polymorphs, artefact_screened=not a.include_artefacts,
                exclude_hydrogen={"auto": "auto", "exclude": True, "include": False}[a.hydrogen],
                data_dir=a.data_dir)


def _requirements(items):
    from shieldmap.crystals import PRACTICAL, requirements_from
    return PRACTICAL if items is None else requirements_from(items)


def cmd_attenuation(a) -> int:
    from shieldmap.attenuation import attenuation
    r = attenuation(a.material, a.density, source=a.source, energy_keV=a.energy, transmission=a.transmission,
                    match_lead_mm=a.match_lead_mm, coherent=not a.no_coherent, data_dir=a.data_dir)
    print(json.dumps(r.as_dict(), indent=1) if a.json else r)
    return 0


def cmd_query(a) -> int:
    from shieldmap.crystals import rank
    req = _requirements(a.require)
    t = rank(a.source, a.basis, req, n=a.n, **_kw(a))
    if a.json:
        print(json.dumps({**t.attrs, "rows": json.loads(t.to_json(orient="records"))}, indent=1))
        return 0
    print(f"# {t.attrs['source']}, {a.basis}; {t.attrs['requirements']}; {t.attrs['n_candidates']} candidates")
    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.5g}".format):
        print(t.to_string(index=False))
    return 0


def cmd_price(a) -> int:
    from shieldmap.crystals import price
    given = _requirements(a.given)
    out = []
    for req in a.requirement:
        p = price(req, given, a.source, a.basis, **_kw(a))
        out.append(p)
    if a.json:
        print(json.dumps([{"requirement": p.requirement, "given": p.given, "source": p.source, "basis": p.basis,
                           "price": p.price, "increment": p.increment, "unit": p.with_requirement.unit,
                           "frontier_with": [p.with_requirement.material_id, p.with_requirement.formula,
                                             p.with_requirement.value],
                           "frontier_without": [p.without_requirement.material_id, p.without_requirement.formula,
                                                p.without_requirement.value]} for p in out], indent=1))
    else:
        for p in out:
            print(p)
    return 0


def cmd_build(a) -> int:
    from shieldmap import build
    return build.main_cli(a)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="shieldmap", description="Narrow-beam photon attenuation of inorganic crystals "
                                                               "and the price of practical requirements.")
    ap.add_argument("--version", action="version", version=f"shieldmap {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("attenuation", help="attenuation of one material (formula + density, or an MP ID)")
    p.add_argument("material", help="formula such as Bi2O3, or a Materials Project ID such as mp-23074")
    p.add_argument("--density", type=float, default=None, help="g/cm3 (optional for an MP ID)")
    _source_args(p)
    p.add_argument("--transmission", type=float, default=0.01)
    p.add_argument("--match-lead-mm", type=float, default=None,
                   help="target = transmission of this thickness of lead (11.34 g/cm3)")
    p.add_argument("--no-coherent", action="store_true", help="exclude coherent scattering")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_attenuation)

    p = sub.add_parser("query", help="best crystals meeting requirements for a source")
    _req_args(p, True)
    _map_args(p)
    p.add_argument("-n", type=int, default=10, help="number of crystals (default 10)")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("price", help="price of requirements given the rest of a set")
    p.add_argument("requirement", nargs="+", help="requirement(s) to price, e.g. lead_free band_gap>=3.1")
    p.add_argument("--given", "-g", action="append", default=None, metavar="REQ",
                   help="requirements of the set (repeatable; default: practical)")
    _map_args(p)
    p.set_defaults(func=cmd_price)

    p = sub.add_parser("build", help="regenerate the crystals table from primary sources (Materials Project, NIST)")
    from shieldmap import build as _b
    _b.add_arguments(p)
    p.set_defaults(func=cmd_build)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.func(a)
    except (ValueError, RuntimeError) as e:
        print(f"shieldmap: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
