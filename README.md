# MovieLens Rating Prediction with ALS

This project implements a movie recommendation system based on **matrix factorization**, trained with *Alternating Least Squares* (ALS). It starts with an exploration of MovieLens ratings, builds a bias-only model, adds regularized latent factors, then studies overfitting and generates recommendations for a dummy user.

This work accompanies the article *Predicting MovieLens Ratings with Biases and Latent Factors Trained by Alternating Least Squares*.

## Goals

- Explore the distribution of ratings and user/movie degrees;
- compare a bias-only model with a latent-factor model;
- train the parameters with ALS and L2 regularization;
- measure performance with RMSE on a train/test split;
- analyze the effect of `K`, regularization, and the number of ratings per user;
- recommend movies from a given preference.

## Model

For an observed rating `r_ui` from user `u` for movie `i`, the prediction is:

```math
\hat r_{ui} = b_u + b_i + U_u^\top V_i
```

where `b_u` and `b_i` are the user and movie biases, while `U_u` and `V_i` are latent vectors of dimension `K`.

The loss minimized over the training set is:

```math
\frac{\lambda}{2}\sum_{(u,i)}(r_{ui}-\hat r_{ui})^2
+ \frac{\gamma}{2}\left(\sum_u b_u^2 + \sum_i b_i^2\right)
+ \frac{\tau}{2}\left(\sum_u\lVert U_u\rVert^2 + \sum_i\lVert V_i\rVert^2\right).
```

At each ALS iteration, the user parameters are updated while movie parameters are held fixed, and then vice versa. Each subproblem is quadratic; therefore, the training loss should not increase.

## Datasets

The notebooks use the MovieLens datasets from [GroupLens](https://grouplens.org/datasets/movielens/):

- **MovieLens small**: about 100,000 ratings from 610 users, used to develop and validate the pipeline;
- **MovieLens 32M**: 32,000,204 ratings from 200,948 users, used for the main experiments.

The expected files are `ratings.csv` and, to display recommendations, `movies.csv`.

> MovieLens 32M requires substantial memory: Python list-of-tuples structures and their user/movie views can exceed 10 GB of RAM. A Colab High-RAM runtime is recommended.

## Repository structure

| Notebook | Purpose |
| --- | --- |
| [`DatastructforRS+pwlaw (1).ipynb`](./DatastructforRS%2Bpwlaw%20(1).ipynb) | Loads MovieLens 32M, creates `by_user` / `by_movie` structures, and produces histograms and degree-distribution analyses. |
| [`Practical2_+_3 (3).ipynb`](./Practical2_%2B_3%20(3).ipynb) | Small-dataset pipeline: split, bias-only ALS, then latent factors. |
| [`Practical4_overfitting_ALS_recommendations_(1) (2).ipynb`](./Practical4_overfitting_ALS_recommendations_(1)%20(2).ipynb) | Large-scale experiments, Numba acceleration, overfitting analysis, and recommendations. |

## Setup and execution

The notebooks were designed for **Google Colab**: they mount Google Drive and use `/content/...` paths.

1. Download the MovieLens 32M archive from GroupLens and place it in Google Drive, for example at `MyDrive/ml-32m.zip`.
2. Open the notebooks in Colab and run them in this order: exploration, small-dataset development, then 32M experiments.
3. In the final notebook, update the path if necessary:

```python
DATA_DIR = '/content/ml-32m_extracted/ml-32m'
```

To quickly test the workflow with the small dataset, upload its `ratings.csv` at the location used in `Practical2_+_3 (3).ipynb`.

### Python dependencies

```bash
pip install numpy matplotlib numba
```

The notebooks also use the standard-library modules `csv`, `random`, `zipfile`, and `os`. `google.colab` is only required when running in Colab.

## Experimental protocol

- For each user, ratings are shuffled with seed `42`.
- 90% of each user's ratings are used for training and 10% for testing.
- The test set is never used to update parameters.
- The tracked metrics are train/test RMSE and regularized training loss.
- The computationally intensive loops in the 32M notebook are compiled with Numba and parallelized using `prange`.

This per-user split ensures that every user appears in both partitions, making it possible to learn and evaluate each user's latent vector.

## Main results

The following values are reported in the accompanying article.

| Dataset / model | Configuration | Train RMSE | Test RMSE |
| --- | --- | ---: | ---: |
| MovieLens small, bias-only | 6 iterations | 0.783 | 0.877 |
| MovieLens small, biases + factors | `K=10`, 15 iterations | 0.634 | 0.860 |
| MovieLens 32M, bias-only | `λ=1`, `γ=2`, 10 iterations | 0.849 | 0.858 |
| MovieLens 32M, best run | `K=10`, `λ=1`, `γ=2`, `τ=5`, 10 iterations | — | **0.781** |

Latent factors substantially improve test RMSE on MovieLens 32M compared with the bias-only model (0.858 → 0.781). However, they overfit more easily for users with few ratings; increasing `K` without enough regularization widens the train/test RMSE gap.

## Recommendations

The final notebook also trains a model on all ratings, then performs a *fold-in* for a new user. In the example, the dummy user gives five stars to *The Lord of the Rings: The Fellowship of the Ring*.

The ranking score is:

```math
s_i = U_{nouveau}^\top V_i + \alpha b_i
```

With `α = 0.05`, the influence of popularity is limited, and movies with fewer than 100 ratings are excluded. The resulting recommendations include the two other *Lord of the Rings* films and the *Hobbit* trilogy.

## Limitations and future work

- Hyperparameters are selected using one train/test split; a separate validation set would be preferable.
- The model does not include a global mean.
- A time-based split would better reflect a real recommendation scenario.
- RMSE is an offline metric and does not directly measure user satisfaction.
- Cold-start users/movies and items with few ratings remain difficult to handle.

Natural extensions include implicit-feedback data, a global mean, temporal validation, and online evaluation.

## Reference

Liantsoa Rantoniaina Randrianasimbolarivelo, *Predicting MovieLens Ratings with Biases and Latent Factors Trained by Alternating Least Squares*.

The ALS method also follows Ulrich Paquet's *Applied ML at Scale* lecture notes (AIMS South Africa, 2022).
