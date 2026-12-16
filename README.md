# Reproducing and improving LSTM-SC for 24-h load forecasting (AEP)

Term project for *Neural Networks Modelling and Applications* (Asst. Prof. Dr. Fuat Uyguroğlu, Cyprus International University), Route B: reproduce + improve.

Repository: https://github.com/mussambaroukmussa/lstmsc-reproduction · Author: Mussa Mbarouk Mussa (22500798)

Original paper: I. Ullah, S. M. Hasanat, K. Aurangzeb, M. Alhussein, M. Rizwan and M. S. Anwar, "Multi-horizon short-term load forecasting using hybrid of LSTM and modified split convolution," *PeerJ Computer Science* 9:e1487, 2023. Authors' code and data: https://github.com/SyedHasnat/Papers

## What is here

| Path | Content |
|---|---|
| `src/model.py` | LSTM-SC in PyTorch, matching the authors' released Keras model layer by layer |
| `src/data.py` | Loading the authors' processed splits, windowing (24 h in → 24 h out), metrics |
| `src/train.py` | Two-stage training (Adam 1e-3/batch 32, then 1e-4/batch 256; best-validation checkpoint) |
| `src/experiments.py` | All configurations (A–D, C2, 1-h, ISO-NE); `python src/experiments.py CONFIG seed ...` |
| `src/prepare_temperature.py` | Aligns NASA POWER hourly temperature (4 cities) to the AEP timestamps |
| `src/baselines.py` | Persistence, seasonal-naive and ridge-regression references |
| `src/analyse.py` | Summary tables, noise-robustness test, all result figures |
| `src/stats_extra.py` | Paired per-seed differences and day-block bootstrap intervals |
| `src/fig_static.py` | Architecture and data figures |
| `data/` | NASA POWER T2M for Columbus OH, Fort Wayne IN, Charleston WV, Roanoke VA (UTC) and the aligned series |
| `results/` | Per-seed JSON (metrics + learning curves), test predictions, `summary.json` |
| `figures/` | All figures used in the paper |
| `paper/` | Paper source (`build_paper.js`), the .docx and the .pdf |

## Reproduce

```bash
git clone https://github.com/SyedHasnat/Papers ext/Papers        # authors' data
pip install torch numpy pandas scikit-learn matplotlib
export LSTMSC_DATA=ext/Papers/Datasets
python src/prepare_temperature.py
python src/baselines.py
for c in AEP24_B_paper AEP24_E_paper_noSC AEP24_C_temp AEP24_C2_tempahead; do
  python src/experiments.py $c 1 2 3 4 5
done
python src/experiments.py AEP24_A_load 1 2
for c in AEP24_D_temp_noSC AEP24_C3_tempahead_noisytrain; do
  python src/experiments.py $c 1 2 3
done
python src/experiments.py ISONE24_temp 1
python src/experiments.py ISONE24_notemp 1
python src/analyse.py
python src/stats_extra.py   # paired differences + day-block bootstrap
```

Temperature: NASA POWER hourly API, parameter `T2M`, community `RE`, `time-standard=UTC`,
points (lat, lon): Columbus (39.96, −82.99), Fort Wayne (41.08, −85.14), Charleston (38.35, −81.63), Roanoke (37.27, −79.94), 1 Sep 2004 – 5 Aug 2018.

## Configurations

| Name | Inputs | Model |
|---|---|---|
| A | load only | LSTM-SC |
| B | load + 20 calendar features (paper) | LSTM-SC |
| C | B + past temperature | LSTM-SC |
| C2 | C + next-day temperature (perfect forecast; robustness tested with 1–3 °C noise) | LSTM-SC |
| D | C | LSTM-SC without split-convolution modules |
| E | B | LSTM-SC without split-convolution modules |
| C3 | C2, trained with a 2 °C day-long forecast error | LSTM-SC |

## Results (AEP, 24 h ahead, test set, mean ± std over seeds)

| Config | n | MAPE (%) | RMSE (MW) |
|---|---|---|---|
| Reported in the paper (1 run) | 1 | 3.46 | 731.3 |
| B: paper model, our reproduction | 5 | 3.48 ± 0.04 | 727.9 ± 11.4 |
| E: B without split-conv | 5 | 3.33 ± 0.04 | 698.4 ± 12.4 |
| C: + past temperature | 5 | 2.93 ± 0.02 | 627.3 ± 9.2 |
| D: C without split-conv | 3 | 2.87 ± 0.01 | 611.0 ± 3.6 |
| C2: + next-day temperature (perfect forecast) | 5 | 1.91 ± 0.04 | 388.0 ± 5.4 |
| C3: C2 trained with 2 °C daily forecast error | 3 | 2.13 ± 0.05 | 431.4 ± 4.9 |

ISO-NE check (1 seed): 2.69 % with temperature (paper 2.70 %), 2.90 % without (paper 2.90 %).
See `results/summary.json` for everything, including noise-robustness tests.
