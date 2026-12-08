# Chladni forced-response simulation (equal-area aluminium plates)

Thin-plate (Kirchhoff-Love) finite-element model, Python (scikit-fem Morley elements, numpy/scipy/matplotlib).
Plates: 180 mm square and 203.1 mm circle (both 32,400 mm2), 1 mm Al (E=69 GPa, rho=2700, nu=0.33 -- generic 6061-like; alloy not final).
Outer edge free. Centre hub = clamped (or pinned) ring of radius `rc` (default 5 mm) that moves rigidly and vertically.

Run:  pip install scikit-fem scipy numpy matplotlib   then   python run_all.py

## What it computes
* Hub-fixed natural frequencies and mode shapes (`modes.csv`).
* HARMONIC (forced) response at any frequency, including between resonances: base-excitation of the hub, exact mode superposition
  with structural damping (loss factor eta, default 0.01) -- cross-checked against a direct complex solve (<0.1 % difference).
* Optional hub tilt/rocking (fraction of hub amplitude seen at the hub rim) to break symmetry.
* 50-1500 Hz sweep in 0.25 Hz steps (`sweep_50-3000Hz.csv`, `sweep_response.png`) and same-frequency pattern pairs (`patterns_*.png`).
  `chladni.py: Plate(...).response(f, q, tilt, eta)` returns the complex displacement at every mesh vertex for any f you pass.

## Reading the pattern images
White = small amplitude (qualitative powder proxy), red = zero contour of the phase-aligned real displacement (the predicted nodal line).
Scale is per unit hub amplitude. "out-of-phase" = how far the field is from a pure standing wave (near 0 = clean nodal lines).


