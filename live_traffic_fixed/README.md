# Live Traffic Intelligence (corrected project layout)

## Files
- `app.py`: Streamlit dashboard
- `backend.py`: FastAPI GPS ingestion and telemetry API
- `.env.example`: environment-variable template (copy to `.env`)
- `requirements.txt`: Python dependencies

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set a real TomTom key (optional) and a long random `GPS_API_KEY`.
The GPS sender must send the same value in the `X-API-Key` header.

## Run the backend

```powershell
uvicorn backend:app --host 127.0.0.1 --port 8000 --reload
```

Check `http://127.0.0.1:8000/health` and API docs at `http://127.0.0.1:8000/docs`.

## Run the dashboard (open a second terminal)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## GPS POST example

```powershell
$headers = @{ "X-API-Key" = "YOUR_GPS_API_KEY" }
$body = @{
  vehicle_id = "BUS-001"
  latitude = 23.8103
  longitude = 90.4125
  speed_kmph = 24.5
  heading_deg = 90
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/gps" -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

## Important research notes
- TomTom Flow API observations are sampled by road-edge midpoint. API coverage is therefore partial when the network has more edges than the request limit.
- OSM road topology and fallback speeds are not live traffic measurements.
- Regression MAE/RMSE/MAPE and congestion-classification Accuracy/Precision/Recall/F1 are different evaluations. Use timestamp-aligned ground truth for defensible results.
- A Streamlit refresh is not the same as a GPS device streaming continuously. The GPS sender must periodically POST real positions.
- Keep `.env` private and never commit it to GitHub. Commit `.env.example` instead.
