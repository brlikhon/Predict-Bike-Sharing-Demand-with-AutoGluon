# Bike Sharing Demand Prediction with AutoGluon

This project demonstrates the use of AutoGluon for predicting bike sharing demand using machine learning. The project is part of the AWS Machine Learning Scholarship Program.

## Project Overview

The goal of this project is to predict the number of bikes that will be rented at each hour of the day, given various features such as weather conditions, time of day, and seasonal information. This prediction model can help bike sharing companies optimize their bike distribution and maintenance schedules.

## Reproduce a calendar baseline

Can an hourly average distinguish a Monday commute from a Sunday morning? Use [the training CSV](likhon-udacity/project/train.csv) for a quick check before training an ensemble.

- Fit on observations before 1 October 2012. Reserve the remaining 1,367 rows for evaluation.
- Compare the average for the hour with the average for that hour and working-day status. Exclude `casual` and `registered` because their sum gives the target.
- Compare mean absolute error across all held-out hours and the 234 working-day observations starting at 07:00–09:00 or 16:00–18:00 inclusive.

The [worked comparison and downloadable script](https://brlikhon.tech/case-studies/bike-sharing-demand-prediction.html#temporal-features) show why an overall error of 71.66 rentals per hour can hide an error of 157.43 during the commute. This separate baseline uses the available hours on days 1–19 and does not measure the AutoGluon competition submission.

## Features

- Data preprocessing and feature engineering
- Model training using AutoGluon
- Hyperparameter optimization
- Model evaluation and comparison
- Submission generation for Kaggle competition

## Project Structure

```
likhon-udacity/project/
├── scholarship-project.ipynb    # Main Jupyter notebook
├── train.csv                    # Training dataset
├── test.csv                     # Test dataset
├── sampleSubmission.csv         # Sample submission format
├── submission.csv               # Generated predictions
├── img/                         # Project images and visualizations
└── kaggle_config/              # Kaggle API configuration
```

## Setup Instructions

1. Clone this repository:
```bash
git clone https://github.com/brlikhon/Predict-Bike-Sharing-Demand-with-AutoGluon.git
```

2. Install required dependencies:
```bash
pip install autogluon
pip install kaggle
```

3. Configure Kaggle API:
   - Place your `kaggle.json` file in the `kaggle_config` directory
   - Ensure the file has the correct permissions

4. Run the Jupyter notebook:
```bash
jupyter notebook likhon-udacity/project/scholarship-project.ipynb
```

## Results

The [original project report](likhon-udacity/project/report-template.md) describes how feature changes affected each training run and how predictions were prepared for submission.

## License

This project is part of the AWS Machine Learning Scholarship Program.

## Author

- [brlikhon](https://github.com/brlikhon)
