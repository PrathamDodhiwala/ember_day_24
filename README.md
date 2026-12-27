# EMBER — Wildfire Simulation & Spatial Risk Lab | Day 24/60

[![Watch the demo](media/poster.jpg)](media/demo.mp4)

▶ **[Watch the demo video](media/demo.mp4)**


A Streamlit educational wildfire-spread simulator using a stochastic cellular automaton and synthetic vegetation/moisture terrain. **Not for real-world wildfire prediction or emergency decisions.**

## Run (Windows / Python 3.10)
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Workspaces
- Live simulation: interactive step scrubber, fire-front map, metrics and timeline
- Terrain intelligence: synthetic vegetation and moisture maps and distributions
- Scenario comparison: compare current and intervention parameters
- Data & export: spatial grid CSV, time-series CSV and JSON metadata

## Methodology
A 52x52 grid holds non-burnable, vegetation, burned and burning cells. Burning cells may ignite adjacent vegetation stochastically according to local vegetation, baseline moisture, global dryness, and wind direction/alignment. Burning cells transition to burned after one step. Firebreaks are idealized vertical non-burnable strips. Terrain and simulation are deterministic for a given seed and settings, but they are not physically calibrated. All units are dimensionless; there are no real-world area, distance, or time claims.

## Dependencies
Streamlit, NumPy, Pandas, Plotly. No API keys, external datasets, or model downloads.
