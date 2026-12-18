#!/usr/bin/env bash
set -e
source .venv/bin/activate
DATA=data/nasa_power_golden_co_2023_2023.csv
[ -f "$DATA" ] || python -m src.fetch_nasa_power
python -m src.train --data "$DATA"
python -m src.compare --data "$DATA"
python -m src.horizons --data "$DATA"
streamlit run app.py
