# Wine Style Finder

A machine learning web app that assigns a wine to a style group from its laboratory measurements, using K-Means clustering.

The user enters 11 chemical measurements in a Streamlit form and receives the wine's group, how typical it is of that group, what sets the group apart, and the group's red/white mix and average tasting score. The groups are learned automatically from 5,320 Portuguese Vinho Verde wines.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)

## Features

- Single-page form: enter the measurements, press **Find style**, read the result. No group names are shown until the user submits.
- Group name, group size, and a "how typical" score for the entered wine.
- A "close call" note when the wine sits between two groups.
- Warning when an input lies outside the range of the training data.
- The model trains automatically on first launch if no saved model is found, and retrains if the saved model is from an older version of the code.

## Project Structure

```
wine-style-finder/
├── app.py                      # Streamlit application
├── train.py                    # Choosing K, evaluation, saving the model
├── requirements.txt            # Python dependencies
├── src/
│   └── model.py                # Data loading, K-Means pipeline, assignment helper
├── data/
│   └── wine_chemistry.csv      # 5,320 wines: 11 measurements, quality, type
└── models/                     # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Wine-Style-Finder.git
cd wine-style-finder

python -m venv .venv

pip install -r requirements.txt
```

## Usage

Train the model (about a minute), then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

Fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates and alcohol. Hover over each field for units and the usual range.

### Output

The style group, plus:

- how typical the wine is of its group (percentage of the group's wines it is more typical than);
- the traits that set the group apart from the average wine;
- the group's red/white mix and average tasting score.

## Dataset

Wine Quality dataset (Cortez et al., 2009; UCI Machine Learning Repository): red and white Vinho Verde wines with 11 physicochemical measurements. After removing duplicate rows, 5,320 wines remain (1,359 red, 3,961 white).

Only the 11 measurements are used for clustering. The wine type and tasting score are never used to form groups; they are used afterwards to describe the groups.

## Methodology

1. **Preprocessing:** all measurements are standardised, because K-Means is based on distances.
2. **Choosing K:** K from 3 to 6 is compared on a training set (80%, stratified by wine type). K = 2 is excluded because it only separates red from white, which is already known.
3. **Selection rule:** among values of K whose groups are stable (adjusted Rand index of at least 0.95 when 20% of the wines are dropped and the clustering is repeated), choose the one with the highest silhouette score on the held-out 20%.
4. **Final model:** refit on all 5,320 wines. Groups are named from their own data: the wine type that dominates the group and its most distinctive measurement.
5. **Typicality:** the distance of an entered wine to its group centre is compared with the distances of the wines in that group.

## Results

| K | Silhouette (training) | Silhouette (held-out) | Stability (ARI) |
|---|---|---|---|
| 3 | 0.230 | 0.227 | 0.988 |
| **4** | **0.243** | **0.240** | **0.984** |
| 5 | 0.176 | 0.171 | 0.893 |
| 6 | 0.182 | 0.180 | 0.803 |

K = 4 is selected. The held-out silhouette matches the training value, and the groups barely change when wines are dropped, so the grouping is not an artefact of the particular wines used. K = 5 and K = 6 are less stable and are rejected for overfitting to noise.

The four groups:

| Group | Wines | Share | White wines | Average tasting score |
|---|---|---|---|---|
| Red-style, high volatile acidity | 854 | 16% | 9% | 5.4 |
| White-style, low density | 2,473 | 46% | 98% | 6.1 |
| White-style, high residual sugar | 1,406 | 26% | 100% | 5.6 |
| Red-style, high fixed acidity | 587 | 11% | 7% | 5.8 |

Clustering has no accuracy score because there are no labels to predict. A silhouette of about 0.24 means moderate structure: the groups are real and repeatable, but they overlap and some wines sit near a border, which is why the app reports a "close call" and a typicality score.

## Limitations

- **Moderate separation.** Silhouette is about 0.24, so group boundaries are soft and many wines lie between two groups.
- **Groups describe chemistry, not quality.** Average tasting scores differ only modestly between groups.
- **Regional scope.** The data covers Portuguese Vinho Verde wines only.
- **Out-of-range inputs.** Values far outside the training data give unreliable assignments.
- **Audience.** Inputs are laboratory measurements, so the tool suits producers and testers rather than casual drinkers.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.

