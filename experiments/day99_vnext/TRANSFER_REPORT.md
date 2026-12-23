# Additional local transfer experiments (not promoted)

After vNext CI launched, two extra independent screens were run with the
same partial BIO5 baseline (no CatBoost), native Rust comparisons, five
workers for ordinary CV and four for directional stage/history holdouts.
No Kaggle submissions.

| Candidate | Ordinary baseline | Best ordinary mix | Transfer baseline | Best transfer mix |
|---|---:|---:|---:|---:|
| Feature-family dropout committee (seeds 1705/1706) | .655213 | .655064 | .612411 | .612285 |
| Unlabelled continuous distribution alignment (seeds 1707/1708) | .656051 | .656051 | .612411 | .612349 |

Dropout: 30.6s ordinary, 10.6s grouped. Alignment: 13.5s ordinary, 5.6s grouped.
No consistent gain. Alignment is a research-only stress test using unlabeled
validation covariates; not part of submission inference, and must not be used
in a competition submission without confirming rules on transductive methods.
These results do not estimate the hidden trial cohort. Keep the 0.71 model
until an independent full-model test shows an improvement.
