"""shieldmap: narrow-beam photon attenuation of inorganic crystals and the price of practical requirements.

Public API
  attenuation(material, density, source=..., transmission=0.01)   attenuation of one material
  mu_rho(formula, energy_keV)                                      mass attenuation coefficient (XCOM, mixture rule)
  load_crystals(data_dir=None)                                     the crystals table of the map
  Requirements, PRACTICAL, requirements_from([...])                requirement sets
  select(requirements)                                             crystals that meet requirements
  rank(source, basis, requirements, n=10)                          best crystals for a source
  frontier(source, basis, requirements)                            the frontier crystal
  price(requirement, given=PRACTICAL, source=..., basis=...)       price of a requirement given the rest of a set
"""
from shieldmap.attenuation import Attenuation, attenuation, mu_rho
from shieldmap.crystals import (NONE, PRACTICAL, Frontier, Price, Requirements, frontier, parse_requirement, price,
                                rank, requirements_from, select)
from shieldmap.data import load_crystals

__version__ = "2.0.0"

__all__ = ["Attenuation", "Frontier", "NONE", "PRACTICAL", "Price", "Requirements", "__version__", "attenuation",
           "frontier", "load_crystals", "mu_rho", "parse_requirement", "price", "rank", "requirements_from",
           "select"]
