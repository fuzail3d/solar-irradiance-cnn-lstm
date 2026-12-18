@echo off
call .venv\Scripts\activate
set DATA=data\nasa_power_golden_co_2023_2023.csv
if not exist %DATA% python -m src.fetch_nasa_power || goto :error
python -m src.train --data %DATA% || goto :error
python -m src.compare --data %DATA% || goto :error
python -m src.horizons --data %DATA% || goto :error
echo.
echo All done. Opening the dashboard (Ctrl+C to stop)...
streamlit run app.py
goto :eof
:error
echo.
echo A step failed; see the message above.
pause
