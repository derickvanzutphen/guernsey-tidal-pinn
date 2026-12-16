"""Physical constants and the tidal constituent table."""

R_EARTH = 6_371_000.0      # m
OMEGA_EARTH = 7.2921159e-5  # rad/s
GRAVITY = 9.81             # m/s^2
DRAG_COEFF = 0.0025        # quadratic bottom drag, dimensionless
MIN_DEPTH = 2.0            # m, floor on total water depth to avoid division by ~0

# Angular speeds in degrees per hour (Doodson / IHO standard values).
# Chosen so every pair is separable (Rayleigh criterion) with ~9 months of
# hourly training data: T2 (too close to S2) and SA/SSA (need > 1 year) are
# left out. Shallow-water constituents (M4, MS4, M6 ...) matter in the
# English Channel, where the tide is strongly distorted.
CONSTITUENTS_DEG_PER_HOUR = {
    "MSF": 1.0158958,
    "Q1": 13.3986609,
    "O1": 13.9430356,
    "P1": 14.9589314,
    "K1": 15.0410686,
    "2N2": 27.8953548,
    "MU2": 27.9682084,
    "N2": 28.4397295,
    "NU2": 28.5125831,
    "M2": 28.9841042,
    "L2": 29.5284789,
    "S2": 30.0000000,
    "K2": 30.0821373,
    "M3": 43.4761563,
    "MN4": 57.4238337,
    "M4": 57.9682084,
    "MS4": 58.9841042,
    "2MN6": 86.4079380,
    "M6": 86.9523127,
    "2MS6": 87.9682084,
    "M8": 115.9364166,
}

M2_RAD_PER_S = CONSTITUENTS_DEG_PER_HOUR["M2"] * 3.141592653589793 / 180.0 / 3600.0

# Named places used for gauge layouts and for site-level evaluation (lat, lon).
# Harbour positions are approximate; each is snapped to the nearest ocean cell.
HARBOUR_GAUGES = {
    "St Peter Port (Guernsey)": (49.455, -2.528),
    "Braye (Alderney)": (49.723, -2.195),
    "Maseline (Sark)": (49.432, -2.343),
    "Rosaire (Herm)": (49.469, -2.447),
    "Bonne Nuit (Jersey)": (49.254, -2.130),
}

# Tidal-stream sites of interest (mid-channel positions, approximate).
CURRENT_SITES = {
    "Little Russel": (49.475, -2.490),
    "Big Russel": (49.450, -2.410),
    "Alderney Race": (49.700, -2.070),
    "The Swinge": (49.725, -2.245),
}
