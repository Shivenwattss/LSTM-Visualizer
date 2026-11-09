# LSTM Cell Playground

An interactive educational LSTM cell simulator built with Streamlit, NumPy, and Plotly.

## Run locally

```bash
pip install -r requirements.txt
streamlit run lstm_visualizer.py
```

## What it demonstrates

- Forget, input, and output gate controls
- Candidate memory and cell-state update
- Hidden-state calculation
- A visual information-flow diagram
- Live calculations and quick experiment presets

**Note:** This is a scalar teaching simulator. Real LSTM networks use vector-valued states and learn gate values from inputs and trainable weights.
