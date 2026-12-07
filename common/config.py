"""Shared data contract and illustrative input used by the CI smoke fixture."""

FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
TARGET = "CO"
OTHER_TARGET = "NOX"  # never a feature
YEAR_COL = "year"  # metadata only, never a feature

UNITS = {
    "AT": "°C", "AP": "mbar", "AH": "%", "AFDP": "mbar", "GTEP": "mbar",
    "TIT": "°C", "TAT": "°C", "TEY": "MWh", "CDP": "mbar",
}

# Plausible physical ranges (generous, wider than observed UCI ranges).
RANGES = {
    "AT": (-15.0, 55.0),
    "AP": (950.0, 1060.0),
    "AH": (0.0, 110.0),
    "AFDP": (0.0, 15.0),
    "GTEP": (10.0, 50.0),
    "TIT": (900.0, 1200.0),
    "TAT": (450.0, 650.0),
    "TEY": (80.0, 220.0),
    "CDP": (5.0, 25.0),
}
CO_MAX_PLAUSIBLE = 100.0

SMOKE_INPUT = dict(AT=6.86, AP=1007.9, AH=96.8, AFDP=3.5, GTEP=19.66, TIT=1059.2,
                   TAT=550.0, TEY=114.7, CDP=10.6)
