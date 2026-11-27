# Energy Disaggregation with Recurrent Neural Networks (SimpleRNN vs LSTM vs GRU)

Coursework for **Neural Networks & Computer Vision** (Assignment 2), Department of Applied Informatics, University of Macedonia.

A sequence-to-sequence **Non-Intrusive Load Monitoring (NILM)** task. Given a household's total power consumption over a 40-minute window, the model predicts how much of it comes from the **coffee machine**, minute by minute.

## Data

- *Coffee Machine Consumption Dataset*: 50,000 sequences × 40 time steps (1 reading per minute, in Watts). It was provided by the course and is not included here.
- Max normalisation of the inputs (max 1,633.70 W) and outputs (max 1,085.09 W) to [0, 1].
- Chronological split with no shuffling: 70% train / 10% validation / 20% test.

## Models

All three models have the same structure and differ only in the recurrent cell:

| Model | Layer 1 | Layer 2 | Output | Params |
|---|---|---|---|---|
| SimpleRNN | SimpleRNN(64) | SimpleRNN(32) | TimeDistributed Dense(1) | 7,361 |
| LSTM | LSTM(64) | LSTM(32) | TimeDistributed Dense(1) | 29,345 |
| GRU | GRU(64) | GRU(32) | TimeDistributed Dense(1) | 22,305 |

Training setup: MSE loss, up to 50 epochs, early stopping (patience 5, best weights restored), seed 2025, TensorFlow 2.19.

## Results (test set, denormalised, in Watts)

| Model | Mean RMSE | Mean MAE | Mean Max Error |
|---|---|---|---|
| SimpleRNN | 0.101 | 0.092 | 0.192 |
| **LSTM** | **0.081** | **0.065** | **0.184** |
| GRU | 0.098 | 0.085 | 0.201 |

**LSTM** gives the lowest error on every metric. GRU converges fastest (6 epochs). SimpleRNN showed training instability. Because the appliance is rarely ON, every model has trouble reproducing the ON periods. Weighted losses or attention-based seq2seq models are possible next steps.

The full analysis, with plots, is in the [report](report/report_gr.pdf) (in Greek).

## Results (figures)

Sample sequences: total household consumption (blue) vs. coffee machine consumption (red):

<p align="center"><img src="report/figures/sample_sequences.png" width="80%"></p>

Training and validation loss curves for all three models:

<p align="center"><img src="report/figures/training_curves_rnn_lstm_gru.png" width="80%"></p>

RMSE per test sequence for the three architectures:

<p align="center"><img src="report/figures/rmse_per_sequence.png" width="80%"></p>

## Repository structure

```
notebooks/rnn_lstm_gru_energy_disaggregation.ipynb   # full pipeline (Google Colab)
report/report_gr.pdf                                 # written report (Greek)
report/figures/                                      # plots referenced above
requirements.txt
```

## How to run

1. Put the dataset files (`Input_Data.txt`, `Output_Data.txt`, `CoffeeMachinemaxAgg.txt`, `CoffeeMachinemaxApp.txt`) in a folder in your Google Drive.
2. Open the notebook in Google Colab and change the data path in the first cell to that folder.
3. Run all cells.

## Authors

- **Stylianos Zapartas** (ics24040)
- **Dimitra Bazouki** (ics24116)

Department of Applied Informatics, University of Macedonia, Thessaloniki, Greece.
