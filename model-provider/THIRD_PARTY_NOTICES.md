# Packaged model provider notices

The model provider is a separate local process. The installer includes the
corresponding package metadata and licence files under the embedded Python
runtime's `Lib/site-packages` directory.

Primary forecasting packages:

- CPython — Python Software Foundation License.
- NumPy — BSD-3-Clause.
- pandas — BSD-3-Clause.
- SciPy — BSD-3-Clause.
- scikit-learn — BSD-3-Clause.
- StatsForecast — Apache-2.0.
- XGBoost CPU — Apache-2.0.
- LightGBM — MIT.
- CatBoost — Apache-2.0; the full standard licence is also copied to
  `licenses/CatBoost-Apache-2.0.txt` because its Windows wheel declares the
  licence in metadata but does not contain a separate licence file.
- Prophet — MIT.

Transitive dependencies retain their own notices inside their installed
`.dist-info` metadata. `packages.lock.json`, generated during packaging, records
the exact versions shipped in a particular installer.

No Chronos weights or TimesFM weights
are included in this model pack.
