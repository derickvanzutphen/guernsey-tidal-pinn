"""tidepinn: inferring tidal currents around Guernsey from sparse tide gauges.

Modules
-------
constants   physical constants and the tidal constituent table
data        load the Copernicus AMM15 files into a compact TideData object
geometry    coordinates, bathymetry interpolation, gauge layouts, coastline faces
harmonics   least-squares harmonic analysis (classical tide prediction)
baselines   non-ML methods: spline interpolation and linear momentum inversion
model       the harmonic neural field (space network -> tidal coefficients)
physics     2D nonlinear shallow-water residuals computed with autograd
train       training loop for the PINN and its data-only ablation
metrics     error metrics shared by every method
"""
