Sentiment Analysis of Product Reviews
Overview-
This project performs sentiment analysis on e-commerce product reviews using Natural Language Processing (NLP) techniques and Machine Learning.
The goal is to classify reviews into **positive** and **negative** sentiments and extract meaningful insights from textual data.
 Dataset-
- Source: Amazon Reviews Dataset
- Size: ~5000 sampled reviews from a large-scale dataset
- Labels: Derived from review polarity (positive / negative)
Technologies Used-
- Python
- Pandas
- NLTK (Natural Language Toolkit)
- Scikit-learn
- Matplotlib & Seaborn
 Data Preprocessing-
- Tokenization (splitting text into words)
- Stop-word removal
- Lemmatization (reducing words to base form)
- Text normalization (lowercasing)
Model Used-
- **Multinomial Naive Bayes**
- Feature extraction using **CountVectorizer**
Model Performance-
- Accuracy: ~77–80%
- Evaluated using:
  - Accuracy Score
  - Precision
  - Recall
  - F1-score
 Visualizations-
- Sentiment distribution (bar chart)
- Keyword frequency (WordCloud)
 How to Run-
1. Install dependencies:
```bash
pip install pandas matplotlib seaborn scikit-learn nltk wordcloud
