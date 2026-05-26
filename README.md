# 🤖 Artificial Intelligence Internship Final Submission

<p align="center">
  <b>Two End-to-End AI Projects Demonstrating Machine Learning & Natural Language Processing</b>
</p>

---

## 📌 Overview

This repository contains the final project submission for the **Codec Technology AI Internship**. It showcases two complete, distinct implementations of artificial intelligence designed to solve real-world problems.

The submission focuses on:
1. **Predictive Modeling:** Applying Machine Learning to financial time-series data.
2. **Natural Language Processing (NLP):** Extracting sentiment and semantic meaning from unstructured text.

---

## 🚀 Projects Included

### 1. Stock Price Predictor (Linear Regression)
**File:** `Project1-Stock-Price-Predictor.py`

This project leverages historical stock market data to train a predictive machine learning model. It demonstrates the ability to ingest real-world data and build a continuous-value predictive engine.

* **Data Sourcing:** Automatically fetches live historical market data using the `yfinance` API.
* **Feature Engineering:** Utilizes critical market indicators (`Open`, `High`, `Low`, `Volume`) to predict the `Close` price.
* **Algorithm:** Scikit-Learn's `LinearRegression` model.
* **Evaluation Metrics:** Outputs rigorous performance metrics including **MSE** (Mean Squared Error), **RMSE**, and **R² Score**.
* **Visualization:** Generates a plotted chart mapping actual vs. predicted values for visual analysis.

### 2. Twitter Sentiment Analysis (NLP)
**File:** `Project2-Twitter-Sentiment-Analysis.py`

This project demonstrates a fundamental Natural Language Processing pipeline, converting unstructured social media data into categorized, actionable insights.

* **Data Cleaning:** Uses robust regular expressions (`re`) to sanitize text by removing URLs, mentions, and hashtags.
* **Sentiment Analysis engine:** Utilizes NLTK's Valence Aware Dictionary and sEntiment Reasoner (`VADER`) to calculate a precise polarity score.
* **Classification Algorithm:** Automatically categorizes text into discrete classes: `Positive`, `Negative`, or `Neutral`.
* **Output:** Generates a structured tabular summary of the analyzed data.

---

## 🛠️ Technology Stack & Libraries

| Technology | Purpose |
| ---------- | ------- |
| **Python 3** | Core Programming Language |
| **Scikit-Learn** | Machine Learning algorithms and metrics |
| **NLTK (VADER)** | Natural Language Toolkit for Sentiment Analysis |
| **Pandas** | Data structuring, cleaning, and manipulation |
| **yfinance** | Financial data acquisition API |
| **Matplotlib** | Data visualization and plotting |

---

## ⚙️ Installation and Setup

To run these projects locally, ensure you have Python 3 installed. Then, install the required dependencies via `pip`:

```bash
pip install pandas scikit-learn nltk yfinance matplotlib
```

### Running Project 1 (Stock Predictor)
Execute the script from your terminal:
```bash
python Project1-Stock-Price-Predictor.py
```
*Note: This will download stock data, print the evaluation metrics to the console, and generate a chart image (`Project1_Prediction_Plot.png`).*

### Running Project 2 (Sentiment Analysis)
Execute the script from your terminal:
```bash
python Project2-Twitter-Sentiment-Analysis.py
```
*Note: The script will automatically download the VADER lexicon if it is not already present on your system before processing the data.*

---

## 🧑‍💻 Submitted By
**Sneha Kumari**
*Codec Technology AI Intern*
