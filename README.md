# Twitter Sentiment Analysis Tool

A comprehensive sentiment analysis tool for classifying tweets as positive, negative, or neutral using Natural Language Processing (NLP) libraries.

## Features

- **Multi-approach Sentiment Analysis**
  - VADER (Valence Aware Dictionary and sEntiment Reasoner)
  - TextBlob sentiment analysis
  - Support for both lexicon-based and machine learning approaches

- **Text Preprocessing**
  - URL, mention, and hashtag removal
  - Text cleaning and normalization
  - Tokenization
  - Optional lemmatization
  - Optional stopword removal

- **Comprehensive Analysis**
  - Individual tweet sentiment classification
  - Batch processing of multiple tweets
  - Confidence scoring for predictions
  - Aggregate statistics and reporting

- **Visualizations**
  - Sentiment distribution pie charts
  - Score distribution histograms
  - Confidence vs. score scatter plots
  - Statistical dashboard

- **Data Handling**
  - Support for CSV, JSON, and Python list inputs
  - Automatic tweet column detection
  - Results export in multiple formats

## Project Structure

```
Twitter-Sentiment-Analysis/
├── main.py                          # Main application entry point
├── sentiment_analyzer.py             # Core sentiment analysis engine
├── preprocess.py                     # Text preprocessing utilities
├── data_handler.py                   # Data loading and saving
├── visualizer.py                     # Visualization utilities
├── sample_tweets.csv                 # Sample tweet data
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Installation

1. Clone or download the project
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start

Run the main analysis on sample data:
```bash
python main.py
```

This will:
- Load tweets from `sample_tweets.csv`
- Preprocess and analyze sentiment
- Display results and statistics
- Generate visualizations
- Save results to CSV and JSON

### Using as a Library

```python
from sentiment_analyzer import SentimentAnalyzer
from preprocess import TweetPreprocessor

# Initialize analyzer
analyzer = SentimentAnalyzer()
preprocessor = TweetPreprocessor()

# Analyze a single tweet
tweet = "I absolutely love this product! Amazing quality!"
cleaned = preprocessor.clean_text(tweet)
result = analyzer.analyze_tweet(cleaned)

print(f"Sentiment: {result['sentiment']}")
print(f"Score: {result['compound_score']:.3f}")
print(f"Confidence: {result['confidence']:.1%}")
```

### Batch Analysis

```python
tweets = [
    "Great product! Highly recommended.",
    "Terrible experience, very disappointed.",
    "It's okay, nothing special."
]

results = analyzer.analyze_batch(tweets)
stats = analyzer.aggregate_results(results)

print(f"Positive: {stats['positive_ratio']:.1%}")
print(f"Negative: {stats['negative_ratio']:.1%}")
print(f"Neutral: {stats['neutral_ratio']:.1%}")
```

### Data Loading

```python
from data_handler import TwitterDataHandler

handler = TwitterDataHandler()

# Load from CSV
df = handler.load_csv('tweets.csv')

# Load from JSON
df = handler.load_json('tweets.json')

# Load from list
tweets_list = ["tweet1", "tweet2", "tweet3"]
df = handler.load_from_list(tweets_list)

# Save results
handler.save_results(results_df, 'output.csv', format='csv')
```

## Sentiment Classification

### VADER Compound Score
- **Positive**: score >= 0.05
- **Negative**: score <= -0.05
- **Neutral**: -0.05 < score < 0.05

### Confidence Scoring
Confidence indicates how strong the sentiment is:
- Higher values indicate stronger sentiment
- Based on distance from neutral threshold (0.05)
- Range: 0% (very uncertain) to 100% (very confident)

## Analysis Output

### Individual Tweet Analysis
```python
{
    'text': 'preprocessed tweet text',
    'sentiment': 'Positive',  # Positive, Negative, or Neutral
    'compound_score': 0.851,  # -1 to 1
    'confidence': 0.95,       # 0 to 1
    'scores': {
        'vader': {
            'compound': 0.851,
            'positive': 0.537,
            'negative': 0.000,
            'neutral': 0.463
        },
        'textblob': {
            'polarity': 0.75,
            'subjectivity': 0.60
        }
    }
}
```

### Aggregate Statistics
```python
{
    'total_tweets': 100,
    'positive_count': 45,
    'negative_count': 25,
    'neutral_count': 30,
    'positive_ratio': 0.45,
    'negative_ratio': 0.25,
    'neutral_ratio': 0.30,
    'average_score': 0.123,
    'std_score': 0.285,
    'average_confidence': 0.78,
    'min_score': -0.942,
    'max_score': 0.945
}
```

## Preprocessing Options

```python
# Default (minimal preprocessing)
preprocessor = TweetPreprocessor()

# With stopword removal
preprocessor = TweetPreprocessor(remove_stopwords=True)

# With lemmatization
preprocessor = TweetPreprocessor(lemmatize=True)

# Full preprocessing
preprocessor = TweetPreprocessor(remove_stopwords=True, lemmatize=True)

# Get tokens
tokens = preprocessor.preprocess(tweet, return_tokens=True)

# Get cleaned text string
cleaned = preprocessor.preprocess(tweet, return_tokens=False)
```

## Output Files

When running `main.py`, the following files are generated:

1. **sentiment_analysis_results.csv** - Detailed results in CSV format
2. **sentiment_analysis_results.json** - Results in JSON format
3. **sentiment_distribution.png** - Pie chart of sentiment distribution
4. **score_distribution.png** - Histogram of sentiment scores
5. **confidence_vs_score.png** - Scatter plot analysis
6. **statistics_dashboard.png** - Summary statistics visualization

## Sentiment Approaches Comparison

### VADER (Lexicon-based)
- **Pros**: Fast, works well with social media text, handles emojis
- **Cons**: Limited context understanding
- **Best for**: Real-time analysis, social media

### TextBlob (Lexicon-based)
- **Pros**: Simple, provides polarity and subjectivity
- **Cons**: Less sophisticated than VADER
- **Best for**: Quick sentiment checks, simplicity

## Performance Considerations

- **Speed**: Lexicon-based methods (VADER, TextBlob) are very fast
- **Accuracy**: Works well for general sentiment, may struggle with sarcasm and context
- **Preprocessing**: Minimal preprocessing often gives better results with VADER
- **Batch Processing**: Processes ~1000 tweets per second on modern hardware

## Extending the Tool

### Add Custom Preprocessing

```python
class CustomPreprocessor(TweetPreprocessor):
    def preprocess(self, text, return_tokens=False):
        # Your custom logic
        return super().preprocess(text, return_tokens)
```

### Add New Sentiment Analyzer

```python
class CustomAnalyzer(SentimentAnalyzer):
    def analyze_custom_model(self, text):
        # Your model logic
        return score
```

### Add Custom Visualizations

```python
class CustomVisualizer(SentimentVisualizer):
    def plot_custom(self, results):
        # Your visualization logic
        pass
```

## Limitations

- **Sarcasm**: May not correctly identify sarcastic tweets
- **Context**: Limited understanding of broader context
- **Emojis**: Works better with VADER for emoji-heavy tweets
- **Multiple Sentiments**: Tweets with mixed sentiments classified as dominant sentiment
- **Slang**: May struggle with heavily slang-laden text

## Requirements

- Python 3.7+
- See `requirements.txt` for dependencies

## License

MIT License - Feel free to use and modify

## Contributing

Contributions are welcome! Areas for improvement:
- Machine learning-based sentiment classification
- Support for multiple languages
- Real-time Twitter API integration
- Advanced preprocessing for slang/emojis
- Aspect-based sentiment analysis

## Future Enhancements

- [ ] LSTM/BERT-based models for higher accuracy
- [ ] Multi-language support
- [ ] Real Twitter API integration
- [ ] Web interface/dashboard
- [ ] Emotion detection (anger, joy, sadness, etc.)
- [ ] Aspect-based sentiment analysis
- [ ] Trend analysis over time
- [ ] API endpoint for deployment

## References

- VADER Sentiment Analysis: https://github.com/cjhutto/vaderSentiment
- TextBlob: https://textblob.readthedocs.io/
- NLTK: https://www.nltk.org/
- Sentiment Analysis Overview: https://en.wikipedia.org/wiki/Sentiment_analysis
