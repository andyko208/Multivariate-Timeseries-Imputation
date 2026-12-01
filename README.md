# Reconstructing missing sensor readings

When a truck sensor stops reporting, can the other sensors help fill the gap? This GAN experiment explored that question for Caterpillar equipment. This demo hides 500 readings from one of 15 synthetic channels and compares two saved generators with two simple ways to fill the gap.

![Synthetic sensor readings before, during and after a shaded gap, with four estimates overlaid on the hidden signal](results/synthetic-gap.png)

On this synthetic gap, straight-line interpolation had the lowest mean absolute error (0.531). The two generators scored 0.790 and 6.587 in the same signal units.

[Explore the demo](demo.ipynb) · [Inspect the model](imputation/model.py) · [Compare the scores](results/synthetic-scores.csv)

### Run the example

From the repository root with Python 3.11:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook demo.ipynb
```

Run all cells to regenerate the plot and scores.
