# High-context vs. low-context sensitivity in LLMs

By Tanvi Vidyala. Started in COGS 150 (2025), experiment redone in 2026.

## Question

Do language models assign significantly lower surprisal to low-context speech acts compared to high-context ones?

## Design

There are 40 short scenes across eight speech acts. Each has a direct line, an indirect line and an unrelated control line, plus a fitting reply and another reply. The scene and both replies stay fixed, so only the spoken line changes.

Preference is the surprisal of the other reply minus the surprisal of the fitting one, in bits. The planned comparison is direct against indirect, paired by item.

## Results

| Model | Direct minus indirect (bits) | 95% interval | p |
|---|---|---|---|
| distilgpt2 | 0.50 | -0.08 to 1.07 | 0.10 |
| gpt2-medium | 1.64 | 0.71 to 2.60 | 0.001 |
| mBERT | 0.30 | -0.25 to 0.88 | 0.38 |
| XLM-R | 1.24 | 0.51 to 1.98 | 0.002 |

gpt2-medium and XLM-R leaned more toward the fitting reply after direct speech. The other two showed no clear difference. The fitting reply already won on 63% to 75% of items after the control line, so the other replies were too easy to rule out. No human raters have checked the items, and the results say nothing about cultural bias or current chat models.

<iframe src="assets/preference_plot.html" width="900" height="500" frameborder="0"></iframe>

<iframe src="assets/accuracy_plot.html" width="900" height="500" frameborder="0"></iframe>

<iframe src="assets/difference_plot.html" width="900" height="500" frameborder="0"></iframe>

## Run it

```bash
python3 make_stimuli.py
python3 run_experiment.py
```

Needs torch, transformers, pandas, scipy and plotly. `stimuli.csv` has the items, `results.csv` every score and `summary.csv` the statistics.

## The first version

`cogs150.ipynb` and `original/results.csv` are the class project. It compared different final words across conditions, had no statistical test and no gpt2-medium scores, and its stated conclusion did not match its saved results.
