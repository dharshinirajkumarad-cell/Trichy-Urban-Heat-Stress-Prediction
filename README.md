# Trichy Urban Heat Stress Prediction

Ward-wise urban heat-stress assessment and 7-day forecasting for the 65 wards of Tiruchirappalli (Tamil Nadu, India)
using LST, NDVI, rainfall and population density.

> **Status:** Start with initial prototype and tested on *synthetic fixtures*. Real results require the ward boundary file and the Earth
> Engine daily exports (see `data/README.md`). No real model metrics or forecasts are published in this repo yet.

## Quick start
```bash
# VS Code (Windows PowerShell)
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                                   # runs on synthetic fixtures only
python -m src.data_collection wards-standardize --input data/raw/boundaries/export.json
python -m src.validation                    # check wards + rasters
python -m src.pipeline features
python -m src.pipeline hsi                  # HSI, risk map, sensitivity
python -m src.pipeline spatial-model
# after the Earth Engine daily export + weather download (data/README.md):
python -m src.pipeline forecast-train
python -m src.pipeline forecast
streamlit run dashboard/app.py
```
Google Colab: `!git clone <your repo>`, `%cd Trichy-Urban-Heat-Stress-Prediction`, `!pip install -r requirements.txt`, then the
same commands (prefix with `!`). Earth Engine exports are easiest in Colab (`ee.Authenticate()` works there).

## Layout
`gee/` Earth Engine exports · `src/` pipeline modules · `dashboard/app.py` Streamlit · `tests/` pytest (+ labelled fixtures)
· `docs/methodology.md` · `results/` generated outputs · `notebooks/ADS_Original.ipynb` (untouched) and `ADS_Improved.ipynb`.

## What is different from the original notebook
No random forecast values; HSI thresholds that populate all classes; rainfall NaN problem handled and reported;
chronological validation with baselines; every run records data provenance (`results/RUN_METADATA.json`).
