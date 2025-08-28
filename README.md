# Cell Therapy Suite Capacity Modeler

A Streamlit app to simulate annual throughput for cell therapy manufacturing under **Dedicated** and **Ballroom** modes. Includes Excel export, Gantt views, and bottleneck diagnostics.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Key Assumptions (defaults)
- Cycle length: 180 days
- Processing days per lot: 20 (evenly spaced)
- Session: 6 hours, 4 operators
- Incubators: 8 × 4 shelves; 4 shelves/lot
- Rooms: 4
- Staffing: 16 operators available
- Starts: batch_size=1 every 7 days
- Ballroom overlap: 3 sessions/room/day

## Files
- `app.py` – the Streamlit app
- `requirements.txt` – Python dependencies
- `README.md` – this file
