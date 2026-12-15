"""Numbers published with the map (manuscript Table 1, text and the headline table of the data record).

Each price case: (source, basis, requirement, given, exclude_hydrogen, value, printed, frontier without -> with).
``value`` is the published value at full precision (fraction, not %); ``printed`` is the number as printed in the
article (percent), checked to its printed precision. Increments are printed in mm (thickness) or g/cm2 (mass).
All prices are 'given the rest of the practical set' (non-radioactive, lead-free, stable, observed), selected
polymorph, artefact-screened frontier, measured-density point for thickness, coherent scattering included.
"""
PRACTICAL = "practical"

# source, basis, requirement, exclude_hydrogen, value, printed_percent, without, with, printed_increment
PRICES = [
    # Cs-137, thickness
    ("Cs-137", "thickness", "non_radioactive", "auto", 0.185700, None, "Np", "Ir", None),
    ("Cs-137", "thickness", "lead_free", "auto", 0.0, "0", "Ir", "Ir", None),
    ("Cs-137", "thickness", "stable", "auto", 0.0, "0", "Ir", "Ir", None),
    ("Cs-137", "thickness", "observed", "auto", 0.0, "0", "Ir", "Ir", None),
    ("Cs-137", "thickness", "band_gap>=3.1", "auto", 1.345812, "135", "Ir", "BiOF", "27"),
    ("Cs-137", "thickness", "abundance>=1", "auto", 0.230514, "23", "Ir", "W", "4.6"),
    # Cs-137, mass thickness
    ("Cs-137", "mass_thickness", "non_radioactive", "auto", 0.196773, None, "PuH3", "Bi", None),
    ("Cs-137", "mass_thickness", "lead_free", "auto", 0.0, "0", "Bi", "Bi", None),
    ("Cs-137", "mass_thickness", "stable", "auto", 0.0, "0", "Bi", "Bi", None),
    ("Cs-137", "mass_thickness", "observed", "auto", 0.0, "0", "Bi", "Bi", None),
    ("Cs-137", "mass_thickness", "band_gap>=3.1", "auto", 0.050180, "5.0", "Bi", "BiOF", "2.1"),
    ("Cs-137", "mass_thickness", "abundance>=1", "auto", 0.151001, "15", "Bi", "W", "6.2"),
    # Co-60, thickness
    ("Co-60", "thickness", "non_radioactive", "auto", 0.037268, None, "Np", "Ir", None),
    ("Co-60", "thickness", "lead_free", "auto", 0.0, "0", "Ir", "Ir", None),
    ("Co-60", "thickness", "stable", "auto", 0.0, "0", "Ir", "Ir", None),
    ("Co-60", "thickness", "observed", "auto", 0.0, "0", "Ir", "Ir", None),
    ("Co-60", "thickness", "band_gap>=3.1", "auto", 1.303473, "130", "Ir", "HfO2", "47"),
    ("Co-60", "thickness", "abundance>=1", "auto", 0.199820, "20", "Ir", "W", "7.2"),
    # Co-60, mass thickness, hydrogen-containing crystals excluded (the published rule at >= 0.8 MeV)
    ("Co-60", "mass_thickness", "non_radioactive", "auto", 0.097940, None, "Np", "Bi", None),
    ("Co-60", "mass_thickness", "lead_free", "auto", 0.0, "0", "Bi", "Bi", None),
    ("Co-60", "mass_thickness", "stable", "auto", 0.0, "0", "Bi", "Bi", None),
    ("Co-60", "mass_thickness", "observed", "auto", 0.0, "0", "Bi", "Bi", None),
    ("Co-60", "mass_thickness", "band_gap>=3.1", "auto", 0.010021, "1.0", "Bi", "BiOF", "0.78"),
    ("Co-60", "mass_thickness", "abundance>=1", "auto", 0.041881, "4.2", "Bi", "Ca", "3.3"),
    # Co-60, mass thickness, hydrogen-containing crystals included (NH3.H2O = H5NO sets the frontier)
    ("Co-60", "mass_thickness", "non_radioactive", False, 0.016547, None, "Np(BH4)4", "H5NO", None),
    ("Co-60", "mass_thickness", "lead_free", False, 0.0, None, "H5NO", "H5NO", None),
    ("Co-60", "mass_thickness", "stable", False, 0.0, None, "H5NO", "H5NO", None),
    ("Co-60", "mass_thickness", "observed", False, 0.0, None, "H5NO", "H5NO", None),
    ("Co-60", "mass_thickness", "band_gap>=3.1", False, 0.0, None, "H5NO", "H5NO", None),
    ("Co-60", "mass_thickness", "abundance>=1", False, 0.0, None, "H5NO", "H5NO", None),
    # reference X-ray beam RQR6, 12 degree anode, target = transmission of 0.35 mm Pb
    ("RQR6", "thickness", "non_radioactive", "auto", 0.561854, None, "Np", "SmPt3", None),
    ("RQR6", "thickness", "lead_free", "auto", 0.0, "0", "SmPt3", "SmPt3", None),
    ("RQR6", "thickness", "stable", "auto", 0.0, "0", "SmPt3", "SmPt3", None),
    ("RQR6", "thickness", "observed", "auto", 0.0, "0", "SmPt3", "SmPt3", None),
    ("RQR6", "thickness", "band_gap>=3.1", "auto", 1.141550, "114", "SmPt3", "BaLu2O4", "0.24"),
    ("RQR6", "thickness", "abundance>=1", "auto", 0.211425, "21", "SmPt3", "W", "0.044"),
    ("RQR6", "mass_thickness", "non_radioactive", "auto", 0.055798, None, "Pu", "Ce5AgSn3", None),
    ("RQR6", "mass_thickness", "lead_free", "auto", 0.0, "0", "Ce5AgSn3", "Ce5AgSn3", None),
    ("RQR6", "mass_thickness", "stable", "auto", 0.0, "0", "Ce5AgSn3", "Ce5AgSn3", None),
    ("RQR6", "mass_thickness", "observed", "auto", 0.009571, "0.96", "PrSmIn2", "Ce5AgSn3", "0.0027"),
    ("RQR6", "mass_thickness", "band_gap>=3.1", "auto", 0.096451, "9.6", "Ce5AgSn3", "Cs3Er2I9", "0.027"),
    ("RQR6", "mass_thickness", "abundance>=1", "auto", 0.010780, "1.1", "Ce5AgSn3", "Pr5Sn4", "0.0030"),
]

# frontier of the practical set: source, basis, exclude_hydrogen, material_id, formula
FRONTIERS = [
    ("Cs-137", "thickness", "auto", "mp-101", "Ir"),
    ("Cs-137", "mass_thickness", "auto", "mp-23152", "Bi"),
    ("Co-60", "thickness", "auto", "mp-101", "Ir"),
    ("Co-60", "mass_thickness", "auto", "mp-23152", "Bi"),
    ("Co-60", "mass_thickness", False, "mp-1181559", "H5NO"),
]

# thickness relative to lead (11.34 g/cm3) at the measured-density point: material_id, source, value, printed
PB_RELATIVE = [
    ("mp-101", "Cs-137", 0.539300, "0.54"),
    ("mp-101", "Co-60", 0.517087, "0.52"),
    ("mp-91", "Cs-137", 0.663617, "0.66"),
    ("mp-91", "Co-60", 0.620411, "0.62"),
    ("mp-23074", "Cs-137", 1.265098, "1.27"),
    ("mp-352", "Co-60", 1.191095, "1.19"),
]

# density at the measured-density point (g/cm3): material_id, value
DENSITY_POINT = [("mp-101", 22.65), ("mp-23074", 9.213235)]

# thickness for 1 % transmission at Cs-137 printed in the text (cm): material_id, printed
THICKNESS_CS137_CM = [("mp-101", "1.99"), ("mp-23074", "4.66")]
