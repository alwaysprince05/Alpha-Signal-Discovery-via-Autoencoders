# Alpha Signal Discovery via Autoencoders

Discover hidden (latent) alpha factors in financial signals using deep learning autoencoders. This project generates or ingests engineered market signals, trains a neural autoencoder for dimensionality reduction, and visualizes the learned latent structure in interactive 3D plots and a Streamlit dashboard.

## Overview

Financial returns are often driven by a small number of latent factors that are not directly observable. Autoencoders learn a compressed representation of multi-dimensional signal data, revealing structure in momentum, volatility, trend, carry, skew, and kurtosis features that may correspond to exploitable alpha signals.

**Stack:** Python, PyTorch, Streamlit, Plotly, scikit-learn, pandas, NumPy

## Features

- **Synthetic signal generation** — momentum, volatility, trend, carry, skew, and kurtosis time series
- **CSV upload** — bring your own engineered signals via the Streamlit app
- **Standardized preprocessing** — rolling-window alignment and `StandardScaler` normalization
- **PyTorch autoencoder** — encoder/decoder with configurable latent dimension (2–8)
- **3D latent factor visualization** — interactive Plotly scatter with time-based coloring
- **Animated factor evolution** — watch latent space unfold over time
- **Factor analytics** — return time series, correlation heatmaps, and summary metrics
- **CLI workflow** — run `main.py` to train and export a standalone HTML plot

## Project Structure

```
├── main.py                 # CLI: train autoencoder and export latent_factor_3d.html
├── app.py                  # Streamlit dashboard for interactive exploration
├── latent_factor_3d.html   # Pre-generated 3D visualization (from main.py)
├── LICENSE
└── README.md
```

## Requirements

- Python 3.9+
- PyTorch
- Streamlit (for the dashboard)
- Plotly
- scikit-learn
- pandas
- NumPy

## Installation

```bash
git clone git@github.com:alwaysprince05/Alpha-Signal-Discovery-via-Autoencoders.git
cd Alpha-Signal-Discovery-via-Autoencoders
pip install torch streamlit plotly scikit-learn pandas numpy
```

## Usage

### Option 1 — CLI (`main.py`)

Train on synthetic signals and open an interactive 3D plot in your browser:

```bash
python main.py
```

This writes `latent_factor_3d.html` and opens it automatically.

### Option 2 — Streamlit dashboard (`app.py`)

Launch the interactive quant dashboard:

```bash
streamlit run app.py
```

In the sidebar you can:

- Choose **Generate Signals** or **Upload CSV**
- Select which signals to include
- Adjust **latent dimension** (2–8) and **training window** size
- Explore 3D latent space, animated evolution, factor returns, and correlation heatmaps

## How It Works

1. **Signals** — six engineered features are built from a random walk (or loaded from CSV).
2. **Preprocessing** — rolling mean alignment and z-score normalization produce a stable input matrix.
3. **Autoencoder** — a feed-forward encoder maps inputs to a low-dimensional latent space; the decoder reconstructs the original signals. Training minimizes MSE reconstruction loss.
4. **Visualization** — latent factors are plotted in 3D (when latent dim ≥ 3) with date hover labels, plus derived analytics on factor dynamics and correlations.

## Output

| Artifact | Description |
|----------|-------------|
| `latent_factor_3d.html` | Standalone interactive 3D plot (from `main.py`) |
| Streamlit charts | Live 3D space, animation, returns, and heatmap (from `app.py`) |

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Author

**alwaysprince05**

---

Contributions and improvements are welcome. Open an issue or submit a pull request on GitHub.
