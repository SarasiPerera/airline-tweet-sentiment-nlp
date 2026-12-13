# Sentiment Analysis of US Airline Tweets

Classifies tweets about US airlines as **positive**, **neutral** or **negative** using TF-IDF features with Multinomial Naive Bayes and Random Forest classifiers.

## Problem

Sentiment analysis determines the opinion expressed in a piece of text. This project trains machine learning models to predict the sentiment of tweets posted about US airlines.

## Dataset

- Source: [Twitter US Airline Sentiment (Kaggle)](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
- File: `data/Tweets.csv` (14,640 tweets, 15 columns)
- Only two columns are used: `text` (the tweet) and `airline_sentiment` (the label)
- Class distribution (imbalanced): negative 9,178, neutral 3,099, positive 2,363

## Approach

1. **Load** the data and keep `airline_sentiment` and `text`
2. **Clean the text:** lowercase, remove URLs, tokenise, remove English stop words, apply Porter stemming
3. **Extract features:** TF-IDF with the 3,000 most important words
4. **Split:** 80% train / 20% test (`random_state=2`)
5. **Train and compare** two classifiers

## Results

| Model | Test accuracy |
|---|---|
| Multinomial Naive Bayes | 0.72 |
| Random Forest | 0.75 |

Random Forest is run without a fixed `random_state`, so its accuracy can vary by about 0.01 between runs. Because most tweets are negative, accuracy alone can hide weaker performance on the neutral and positive classes. The notebook includes confusion matrices and a classification report.

## Project structure

```
├── data/
│   └── Tweets.csv
├── .gitignore
├── LICENSE
├── README.md
└── notebook.ipynb
```

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/SarasiPerera/airline-tweet-sentiment-nlp.git
   cd airline-tweet-sentiment-nlp
   ```
2. Install the dependencies:
   ```bash
   pip install scikit-learn pandas nltk matplotlib jupyter
   ```
3. Open `notebook.ipynb` in Jupyter (or VS Code / Google Colab) and run all cells.

The notebook reads the dataset directly from this repository and downloads the required NLTK data, so an internet connection is needed.

## Tech stack

Python, scikit-learn, NLTK, pandas, matplotlib

## License

This project is licensed under the MIT License.
