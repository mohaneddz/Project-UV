![Project UV cover](screenshots/cover.avif)

# Project UV: UV Index Data Mining and Health Impact Study

Data mining project on UV index behaviour in Algeria and other countries, and how it relates to skin cancer, sunburn and environmental data. It combines analysis notebooks, a model comparison script, a command line trainer and a small Flask and React app.

Data comes from NASA POWER (modeled daily values for one grid point per country, not station measurements), UKHSA sunburn counts, WHO/IARC melanoma rates and ICES ocean data.

---

## What the results do and do not show

- **Nowcast vs forecast.** Tree models score about 0.075 RMSE when they may use same-day weather, mainly shortwave radiation. That estimates *today's* UV from *today's* radiation. Using only calendar features and the UV series' own past, they score about 0.24, against 0.27 for day-of-year climatology and persistence. Real forecasting skill is modest.
- **UV record start.** NASA's UV column starts on 2001-01-01. Earlier rows are dropped, never filled.
- **Melanoma analysis.** Seven countries, one grid point each. The cross-country UV and melanoma correlation is not significant (R² about 0.05, p about 0.65). The data is ecological and cannot show that UV causes melanoma.
- **Web app.** The dashboard shows historical day-of-year averages (climatology), not a weather forecast. The prediction page is a hand-tuned formula, not a trained model. Both say so in the interface.
- **Peak UV.** Risk categories use an assumed factor of 3.8 to turn daily mean UV into a solar noon peak. It is not fitted to measurements.

---

## Quick start

```bash
pip install -r requirements.txt
python compare_models.py          # nowcast vs forecast vs baselines, writes output/model_comparison.csv
python main.py                    # interactive model trainer
```

Run the notebooks from the project folder in Jupyter. Good entry points: `eda.ipynb`, `algeria-uv.ipynb`, `risk_classification.ipynb`, `cancer_assessment.ipynb`.

### Web app

```bash
pip install -r web/backend/requirements.txt
python web/backend/app.py         # API on http://localhost:5000

cd web/frontend
pnpm install --frozen-lockfile
pnpm dev                          # set VITE_API_URL in .env to change the API address
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Layout

| Path | Contents |
|---|---|
| `data/` | Algeria, country UV and cancer, race, sunburn and ocean datasets |
| `utils/` | Preprocessing, model families (`ts`, `ml`, `boosters`, `dl`, `tl`), baselines, plotting |
| `main.py` | Interactive trainer |
| `compare_models.py` | Honest nowcast and forecast comparison |
| `*.ipynb` | Analysis notebooks (EDA, models, risk classes, cancer, sunburn, race, ocean) |
| `web/backend`, `web/frontend` | Flask API and Vite React dashboard |
| `output/` | Charts and tables the notebooks produce |
| `tests/` | Preprocessing, baseline and API tests |
| `tmp/`, `backup/` | Earlier experiments and raw downloads kept for reference |

Trained models (`models/`, several GB) and `gen/` are not in git. Retrain with `main.py` or the notebooks.

---

## Known limitations

- One NASA POWER grid point per country. Algeria means Algiers (36.75°N, 3.05°E).
- Single hold-out split, no cross-validation or confidence intervals yet.
- Nordic UV for Denmark and Norway uses Sweden's series as a proxy.
- The transfer learning models need optional packages (`pytorch-tabnet`, `torch`, `tabpfn`).
