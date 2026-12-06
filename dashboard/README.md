# SNF Patient Stratification Dashboard (Dash + Plotly)

Interactive dashboard for the DEPI/AMIT breast-cancer SNF project (Member 6).
Seven tabs: Overview, Networks, Clusters, Clinical, Biomarkers, Patient explorer, Methods & limits.

## Run it (5 steps)

1. Unzip this folder and open a terminal inside it.
2. Create an environment:   `python -m venv .venv`
   - Windows: `.venv\Scripts\activate`      - Mac/Linux: `source .venv/bin/activate`
3. Install:   `pip install -r requirements.txt`
4. Start:   `python app.py`
5. Open **http://127.0.0.1:8050** in your browser. Stop with Ctrl+C.

The `data/` folder is already filled in, so you do not need the big repo files to run the app.

## Files

| File | What it is |
|---|---|
| `app.py` | The whole app. Sections: load data, colours/helpers, figure builders, tab layouts, callbacks. |
| `prepare_data.py` | Rebuilds `data/` from the GitHub repo (only needed when teammates change their results). |
| `assets/style.css` | Page styling (Dash loads it automatically). |
| `data/` | Small files the app reads (about 11 MB). |

## When Member 4 / Member 5 update their results

1. Download the updated repo (GitHub: Code, Download ZIP) and unzip it.
2. Run `python prepare_data.py path/to/unzipped/repo`.
3. Restart `python app.py`. Nothing else changes.

## Where to change things

- Colours: `CLUSTER_COLORS`, `MODALITY_COLORS`, `CAT_COLORS` near the top of `app.py`.
- A chart: edit its function in section 3 (e.g. `volcano_figure`).
- Text on the Overview tab: `tab_overview`. Methods text: `METHODS_MD`.
- Add a tab: write a `tab_xxx()` function, add it to the `TABS` dictionary, add its callback.

## Report figures

Hover over any chart and click the camera icon to save a PNG (exports at 2x resolution).

## Put it on GitHub

Add this whole folder to the repo as `dashboard/` (do not edit other members' files).
The app only reads `dashboard/data/`, so it works for anyone who clones the repo.

## Put it online (optional)

GitHub Pages cannot run Dash. Use a Python host such as Render or PythonAnywhere.
On Render: new Web Service, build command `pip install -r requirements.txt`,
start command `gunicorn app:server` (add `gunicorn` to requirements.txt).

## Troubleshooting

- `python` not found: try `python3`, or install Python 3.10+ from python.org.
- Port 8050 in use: change `app.run(debug=True)` to `app.run(debug=True, port=8051)`.
- Blank charts after editing: refresh the browser (Ctrl+F5).