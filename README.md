# MedLink — Medicine Supply Intelligence Network

> *No clinic left empty-handed.*

MedLink predicts essential medicine stockouts before they happen, detects batches at risk of expiring unused, and connects nearby healthcare facilities so they can safely share surplus stock instead of waiting days for emergency supplier orders.

## Core Modules

- `data_gen.py` — Deterministic simulated datasets (`seed=42`) saved to `data/` (8 facilities, distance matrix, 20 essential medicines, 120-day daily consumption with weekday seasonality/trends/spikes, batch-level inventory, incoming orders, and the Facility A/B/C × Medicine X/Y/Z scenario).
- `forecasting.py` — Seasonal exponential smoothing with weekday patterns, damped trend, prediction intervals, and criticality-weighted stockout risk scoring.
- `expiry.py` — Batch-level FEFO (First-Expired, First-Out) projection flagging expiring units/value and recommending `Use first`, `Transfer`, or `Return to supplier`.
- `redistribution.py` — Safe surplus calculation (`stock - 14d forecast - 7d safety buffer`), multi-factor donor scoring (expiry, distance/ETA, cold-chain compatibility, urgency), and the Connected Network Hub request/sign-off/dispatch/receipt workflow.
- `procurement.py` — Transfer-first procurement planner calculating reorder points, safety stock, and incoming order positions before issuing POs.
- `insights.py` — Plain-English decision explanations comparing the top 3 options, powered by the Gemini API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`) with a built-in offline rule-based fallback.
- `styles.py` — Custom design system (warm `#FAF6F0` background, deep teal `#0F5C5C`, coral `#FF6B57`, Fraunces + DM Sans typography, risk-bordered cards, and themed Plotly charts).
- `app.py` — Interactive Streamlit dashboard with Overview, Connected Network Hub, Forecasting & Expiry, Decision Intelligence & Procurement, Impact Dashboard, What-If Simulator, and *"Show me the story"* mode.

## Running on Windows (PowerShell)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate simulated CSV data
python data_gen.py

# 3. (Optional) Enable Gemini API for AI explanations (otherwise offline engine runs automatically)
$env:GEMINI_API_KEY = "your-api-key-here"

# 4. Run the test suite
python -m pytest -v

# 5. Launch MedLink
python -m streamlit run app.py
```
