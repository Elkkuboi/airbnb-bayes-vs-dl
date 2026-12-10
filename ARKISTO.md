# Arkisto — David vs Goliath (Airbnb HBM vs PyTorch DNN)

Tämä repo on arkistoitu lukutilaan 2026-12-10 (`Elkkuboi/airbnb-bayes-vs-dl`).

## Sisältö

- **Aihe:** Hierarkkisen bayesiläisen mallin (Stan HBM) ja neuroverkon (PyTorch DNN) vertailu Tukholman Airbnb-hinnoittelussa (`paper/main.pdf`, `paper/main.tex`).
- **Tulokset (`output/tables/global_performance.csv`):**
  - Bayes HBM: MAE 582,47 SEK, RMSE 975,53 SEK
  - PyTorch DNN: MAE 549,10 SEK, RMSE 934,04 SEK
- **Koodi:** `src/data_prep.R`, `src/models/{train_bayes.R,bayes_model.stan,train_pytorch.py,extract_goliath.py}`, `src/visualization/`.

## Koulutetut mallisovitteet (suuret binäärit)

Suuria mallitiedostoja (~332 MiB) ei säilytetä GitHubissa:
- `output/models/bayes_fit.rds` (305 MiB)
- `output/models/goliath_model.pth` (2,6 MiB) + hakutaulukot (`.rds`)
- `src/models/bayes_model.rds` (23 MiB)
- `.RData` (2,2 MiB)

Kaikki sovitteet ovat tallessa paikallisessa kurssikansiossa sekä pakattuna arkistopakettiin
`~/Documents/arkistoon-louhelle/airbnb-bayes-vs-dl-mallit-2026-12-10.tar.zst` (siirretään `louhi`-palvelimen `/srv/arkisto`-kansioon).
