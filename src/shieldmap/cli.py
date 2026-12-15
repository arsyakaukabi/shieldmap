"""Command line: shieldmap attenuation | query | price | build."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from shieldmap import __version__

BASES = ("thickness", "mass_thickness")
REQ_FORMS = ("practical, non_radioactive, lead_free, stable, observed, band_gap>=3.1 (eV), abundance>=1 (ppm), "
             "exclude=W,Bi, fully_oxidised, icsd_entries>=3, no_hydrogen, e_hull<=0.1, cubic")
DATA_DIR_HELP = "folder with shieldmap_crystals.parquet (default: SHIELDMAP_DATA_DIR, else download)"


def _source_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", help="Cs-137, Co-60, RQR5, RQR6, RQR8, RQR9 (anode angle 12 degrees; RQR6_th10 or "
                                    "RQR6_th16 for an anode angle of 10 or 16 degrees) or an energy such as "
                                    "'200 keV'")
    g.add_argument("--energy", type=float, metavar="KEV", help="single photon energy in keV")


def _pb_target_args(p: argparse.ArgumentParser, help_text: str) -> None:
    p.add_argument("--pb-target-mm", type=float, default=None, metavar="MM", help=help_text)
    # name used by shieldmap 2.0.0 for 'attenuation'; kept as a hidden alias
    p.add_argument("--match-lead-mm", dest="match_lead_mm", type=float, default=None, help=argparse.SUPPRESS)


def _map_args(p: argparse.ArgumentParser) -> None:
    _source_args(p)
    p.add_argument("--basis", choices=BASES, default="thickness",
                   help="rank by thickness in cm (default) or by mass thickness in g/cm2")
    p.add_argument("--transmission", type=float, default=0.01,
                   help="target transmission (radionuclides and single energies; default 0.01)")
    _pb_target_args(p, "X-ray beams: target = transmission of this lead thickness (0.25, 0.35 or 0.50; "
                       "default 0.35)")
    p.add_argument("--density", choices=("point", "mp"), default="point",
                   help="thickness basis: measured-density point (default) or Materials Project density")
    p.add_argument("--polymorphs", choices=("selected", "lowest_energy", "all"), default="selected",
                   help="entries per formula: the selected polymorph (default: the lowest-energy entry with an "
                        "ICSD match, else the lowest-energy entry), the lowest-energy entry, or all entries")
    p.add_argument("--include-artefacts", action="store_true", help="do not screen likely database artefacts")
    p.add_argument("--hydrogen", choices=("auto", "exclude", "include"), default="auto",
                   help="hydrogen-containing crystals: 'auto' excludes them on the mass basis at >= 0.8 MeV")
    p.add_argument("--data-dir", default=None, help=DATA_DIR_HELP)
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")


def _kw(a) -> dict:
    pb = _pb_target(a)
    return dict(energy_keV=a.energy, transmission=a.transmission, pb_target_mm=pb, density=a.density,
                polymorphs=a.polymorphs, artefact_screened=not a.include_artefacts,
                exclude_hydrogen={"auto": "auto", "exclude": True, "include": False}[a.hydrogen],
                data_dir=a.data_dir)


def _pb_target(a):
    if a.match_lead_mm is not None:
        if a.pb_target_mm is not None:
            raise ValueError("give --pb-target-mm or --match-lead-mm, not both")
        return a.match_lead_mm
    return a.pb_target_mm


def _query_requirements(a):
    """query: -r adds to the practical set; '-r none' or --no-practical starts from no requirement."""
    from shieldmap.crystals import PRACTICAL, as_requirements, requirements_from
    items = a.require or []
    if a.no_practical:
        return requirements_from(items)
    return as_requirements(items) if items else PRACTICAL


def _given(items):
    from shieldmap.crystals import PRACTICAL, requirements_from
    return PRACTICAL if items is None else requirements_from(items)


def cmd_attenuation(a) -> int:
    from shieldmap.attenuation import attenuation
    r = attenuation(a.material, a.density, source=a.source, energy_keV=a.energy, transmission=a.transmission,
                    pb_target_mm=_pb_target(a), coherent=not a.no_coherent, data_dir=a.data_dir)
    print(json.dumps(r.as_dict(), indent=1) if a.json else r)
    if r.thickness_cm is None:
        print("shieldmap: note: no density given; add --density (g/cm3) for the thickness and mu",
              file=sys.stderr)
    return 0


def cmd_query(a) -> int:
    from shieldmap.crystals import rank
    req = _query_requirements(a)
    t = rank(a.source, a.basis, req, n=a.n, **_kw(a))
    if a.json:
        print(json.dumps({**t.attrs, "rows": json.loads(t.to_json(orient="records"))}, indent=1))
        return 0 if len(t) else 1
    print(f"# {t.attrs['source']}, {a.basis}; {t.attrs['requirements']}; {t.attrs['n_candidates']} candidates")
    if t.empty:
        print(f"shieldmap: no crystal meets {t.attrs['requirements']}", file=sys.stderr)
        return 1
    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.5g}".format):
        print(t.to_string(index=False))
    return 0


def cmd_price(a) -> int:
    from shieldmap.crystals import price
    given = _given(a.given)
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
    p.add_argument("--density", type=float, default=None,
                   help="g/cm3, greater than 0 (optional for an MP ID; without it only mu/rho and the mass "
                        "thickness are given)")
    _source_args(p)
    p.add_argument("--transmission", type=float, default=None,
                   help="target transmission of air kerma, between 0 and 1 (default 0.01 for radionuclides and "
                        "single energies)")
    _pb_target_args(p, "target = transmission of this thickness of lead (11.34 g/cm3) for the same beam; "
                       "default 0.35 for the X-ray beams, as in query and price")
    p.add_argument("--no-coherent", action="store_true", help="exclude coherent scattering")
    p.add_argument("--data-dir", default=None, help="used only for Materials Project IDs: " + DATA_DIR_HELP)
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(func=cmd_attenuation)

    p = sub.add_parser("query", help="best crystals meeting requirements for a source")
    p.add_argument("--require", "-r", action="append", default=None, metavar="REQ",
                   help="requirement added to the practical set, repeatable: " + REQ_FORMS +
                        "; '-r none' (or --no-practical) starts from no requirement")
    p.add_argument("--no-practical", action="store_true",
                   help="do not apply the practical set; only the -r requirements")
    _map_args(p)
    p.add_argument("-n", type=int, default=10, help="number of crystals, at least 1 (default 10)")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("price", help="price of requirements given the rest of a set")
    p.add_argument("requirement", nargs="+", help="requirement(s) to price, e.g. lead_free band_gap>=3.1; "
                                                  "accepted: " + REQ_FORMS.replace("practical, ", ""))
    p.add_argument("--given", "-g", action="append", default=None, metavar="REQ",
                   help="the whole reference set, repeatable (default: practical; 'none' for no requirement)")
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
    except (ValueError, TypeError, RuntimeError) as e:
        print(f"shieldmap: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
