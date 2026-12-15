"""shieldmap: narrow-beam photon attenuation of inorganic crystals and the price of practical requirements.

Public API
  attenuation(material, density, source=..., transmission=0.01)   attenuation of one material (X-ray beams: target
                                                                   = transmission of pb_target_mm=0.35 mm of lead)
  mu_rho(formula, energy_keV)                                      mass attenuation coefficient (XCOM, mixture rule)
  load_crystals(data_dir=None)                                     the crystals table of the map
  Requirements, PRACTICAL, NONE, requirements_from([...])          requirement sets (requirements_from: exactly the
                                                                   named requirements)
  select(requirements)                                             crystals that meet requirements; a string or a
                                                                   list of strings adds to PRACTICAL ('none' clears)
  rank(source, basis, requirements, n=10)                          best crystals for a source
  frontier(source, basis, requirements)                            the frontier crystal
  price(requirement, given=PRACTICAL, source=..., basis=...)       price of a requirement given the rest of a set
"""
from shieldmap.attenuation import Attenuation, attenuation, mu_rho
from shieldmap.crystals import (NONE, PRACTICAL, Frontier, Price, Requirements, as_requirements, frontier,
                                parse_requirement, price, rank, requirements_from, select)
from shieldmap.data import load_crystals

__version__ = "2.0.0"

__all__ = ["Attenuation", "Frontier", "NONE", "PRACTICAL", "Price", "Requirements", "__version__", "as_requirements", "attenuation",
           "frontier", "load_crystals", "mu_rho", "parse_requirement", "price", "rank", "requirements_from",
           "select"]
