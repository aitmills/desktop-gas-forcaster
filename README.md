# Unified Demand Workbench

Unified Demand Workbench is a native Windows desktop application for local energy-demand analysis and forecasting. The interface uses Python, PyQt6 Widgets and PyQtGraph. The Windows installer includes Python, Qt and the offline model runtime. Launch from the Start Menu as **Unified Demand Workbench**.

## Workflows

- **Data Studio** opens or accepts dropped CSVs, infers columns, previews rows and runs a quick seasonal benchmark. Use `timestamp` and `demand`, with optional `temperature`, `event_state` and `series_id`. Select a single series before benchmarking. UTC is the default for timestamps without offsets.
- **Dashboard** refreshes AEMO recent flow, uncached history and updated archives on startup. It distinguishes performance from saved live forecasts from historical lead-time tests. Both report MAE, RMSE, bias and WAPE by forecast lead, with coverage counts.
- **Model Lab** configures an AEMO connection point and direction, or a user-imported hourly series. It compares selected models on one seven-day chart, with demand and weather plots. Weather-driven estimators use downloaded Open-Meteo hourly temperature at a configurable regional proxy site. Historical tests use retrospective weather. The app retains forecast vintages in local Parquet and matches them to new actuals. AEMO publishes daily quantities. The hourly chart and export use a connection profile and preserve each model's gas-day total. AEMO forecasts are scored at daily resolution. Imported hourly meters also support standalone hourly forecasts and scoring.
- **East Coast Gas** sums forecast quantities from the current AEMO demand-zone mapping for the system, states and territories, and pipeline names. Mapped deliveries add to demand and mapped receipts subtract. The view reports how many flows were forecast, with a weekly fallback where the chosen model cannot fit. This measures forecast coverage of the mapped network.
- **Weather** starts a background refresh of Brisbane BOM station observations and the seven-day weather forecast, with Open-Meteo for forecast gaps and historical reanalysis. Regional model temperatures refresh separately. The local Brisbane weather tab supports previews, export and applying observations to an imported Brisbane meter series.
- **Hourly Backtests** retains the 17-model laboratory for rolling one-day backtests on hourly observations. The synthetic-data page and sample export are hidden in this release; their source remains available.
- **Event States** charts the probability of the higher-demand operating state estimated by the industrial models, with optional uploaded labels for comparison and Brier scoring. Export the probabilities to CSV.
- **Forecast Runs** reopens local forecasts with their predictions and scorecards. Open earlier Parquet and JSONL runs through their `manifest.json` files. New runs use JSON manifests and Zstandard-compressed Apache Parquet.

Installed data is under `%LOCALAPPDATA%\UnifiedDemandWorkbench\data`. Set `UDW_DATA_DIR` to use a different folder. This release uses the same data folder as version 0.4.1.

### Hourly profiles for AEMO connections

1. Load a connection and flow direction in **Model Lab**, then open **Hourly profile**.
2. Set the gas-day start in AEST. The default is 00:00 AEST. Use the start specified by your pipeline or meter for the reported gas date.
3. Use **Link hourly meter CSV** to associate timestamped nonnegative hourly quantities or average hourly rates with that connection and direction. Supply hour-start timestamps in UTC or with explicit UTC offsets. Linked readings are stored locally. Reimporting adds new hours and updates matching hours.
4. Choose an estimated fallback profile and save the settings. Auto-selection uses connection naming, with a modest intraday shape for unclassified connections. Distribution profiles also use the downloaded hourly temperature when available.
5. Run the selected models. Inspect the hourly chart or export hourly values, gas-day totals and profile provenance as CSV.

The app learns normalized shares from complete positive-volume meter days within the past year. It prefers the same weekday, then matching weekday/weekend days, then all usable days, with a minimum of three complete days. Estimated profiles represent generic load patterns. Meter-derived and estimated profiles preserve daily totals to floating-point precision.

## Run from source or build Setup

The bundled runtime lives under `tools\python`, and additional native dependencies are installed under `tools\native-site`. On a fresh checkout, build the model pack and install the Qt dependencies:

```powershell
.\model-provider\build-model-pack.ps1
.\tools\python\python.exe -m pip install --no-deps --only-binary=:all: --target .\tools\native-site -r .\native_workbench\requirements.lock.txt
.\tools\python\python.exe -m pip install --no-deps --only-binary=:all: --target .\tools\weather-site -r .\native_workbench\requirements-weather.lock.txt
.\run.ps1
```

With Inno Setup 6 installed:

```powershell
.\installer\build-installer.ps1
.\tools\python\python.exe -B -W ignore .\tests\native_smoke.py
```

The Setup executable is written to `dist`. The build also refreshes the repository-root Windows launcher. The forecast engine and desktop application run in the bundled Python interpreter.

The Windows package uses the GPL edition of PyQt6. Dependency licence metadata is included with the bundled packages. Weather providers have separate data attribution and service terms.
