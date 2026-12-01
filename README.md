# Multivariate Timeseries Imputation

**Can neighboring sensors help recover a missing stretch of truck telemetry?**

I used 15 sensor channels to compare how two GAN generators reconstructed gaps of 500 consecutive readings.

**[View the full notebook](GAN_Imputation.ipynb)** · [Inspect the model](imputation/model.py)

## Reconstructing a low-variance gap

![Original readings and Generator 2 estimates across a 500-reading low-variance gap](results/low-variance-gap.png)

_Original sensor readings and Generator 2 estimates across the same 500 samples._

**10.311% normalized mean absolute error** · 85.22 sensor units of mean absolute error

### Explore the experiment

The notebook includes training logs, plots from both generators, and a comparison on a high-variance gap.

_Rerunning the data-loading cells requires the original telemetry and the project’s external `ParquetReader` module._
