# Learning Machine Learning

My notebooks from learning data science and machine learning: pandas and NumPy notes, classic scikit-learn models, Kaggle-style competitions, and neural networks with TensorFlow/Keras.

## Contents

| Path | What it covers |
|---|---|
| `Notes/` | Study notes: NumPy arrays and functions, pandas indexing and pivot tables, data cleaning, linear regression, naive Bayes, SVMs, k-means |
| `EVPurchase/` | EV purchase prediction: EDA, Random Forest / XGBoost / CatBoost baselines, Optuna tuning, and a blended model |
| `SmartphoneAddiction/` | Smartphone addiction classification |
| `Airbnb_listings.ipynb`, `Price_Prediction.ipynb` | Airbnb listings exploration and price prediction (`listings.csv.gz`) |
| `Titanic.ipynb` | Titanic survival prediction |
| `MNIST_Classifier.ipynb`, `MNIST_Classifier_Improved.ipynb` | Handwritten digit classification |
| `Fashion_mnist_cnn.ipynb` | CNN on Fashion-MNIST |
| `ImageDetection.ipynb` | Image detection |
| `WebScraping.ipynb` | Web scraping with requests, BeautifulSoup, and Selenium |
| `Practice Materials/` | Small CSVs used in the notes |
| `ml_map.svg` | scikit-learn "choosing the right estimator" map |

## Setup

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

In VS Code, select the `venv` interpreter as the notebook kernel.

## Data

The large competition datasets aren't committed (they exceed GitHub's file-size limits). Download them from the original competition pages and place them next to the notebooks:

- `EVPurchase/`: `EV_train.csv`, `EV_test.csv`, `EV_sample_submission.csv`
- `SmartphoneAddiction/`: `phone-addiction-train.csv`, `phone-addiction-test.csv`, `sample_submission.csv`
