"""
Sentiment analysis using multiple NLP approaches
"""
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
import numpy as np

# Download VADER lexicon if not present
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')


class SentimentAnalyzer:
    """Multi-approach sentiment analyzer for tweets"""

    def __init__(self):
        self.vader_analyzer = SentimentIntensityAnalyzer()

    def analyze_vader(self, text):
        """
        VADER (Valence Aware Dictionary and sEntiment Reasoner) analysis
        Returns compound score between -1 (most negative) and 1 (most positive)
        """
        scores = self.vader_analyzer.polarity_scores(text)
        return {
            'compound': scores['compound'],
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu']
        }

    def analyze_textblob(self, text):
        """
        TextBlob sentiment analysis
        Polarity: -1 (most negative) to 1 (most positive)
        Subjectivity: 0 (objective) to 1 (subjective)
        """
        blob = TextBlob(text)
        return {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity
        }

    def classify_sentiment(self, compound_score):
        """Classify sentiment based on compound score"""
        if compound_score >= 0.05:
            return 'Positive'
        elif compound_score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    def get_confidence(self, scores):
        """
        Calculate confidence in the sentiment classification
        Higher values indicate stronger sentiment
        """
        vader_scores = scores.get('vader', {})
        if not vader_scores:
            return 0.0

        compound = vader_scores.get('compound', 0)
        # Confidence is how far the compound score is from neutral (0.05 threshold)
        if compound > 0.05:
            confidence = (compound - 0.05) / 0.95  # 0 to 1
        elif compound < -0.05:
            confidence = (abs(compound) - 0.05) / 0.95  # 0 to 1
        else:
            confidence = 0.0

        return min(max(confidence, 0), 1)  # Clamp between 0 and 1

    def analyze_tweet(self, text, include_textblob=True):
        """
        Comprehensive sentiment analysis of a tweet
        Returns VADER scores, sentiment classification, and confidence
        """
        scores = {'vader': self.analyze_vader(text)}

        if include_textblob:
            scores['textblob'] = self.analyze_textblob(text)

        # Classify based on VADER compound score
        compound = scores['vader']['compound']
        sentiment = self.classify_sentiment(compound)
        confidence = self.get_confidence(scores)

        return {
            'text': text,
            'sentiment': sentiment,
            'compound_score': compound,
            'confidence': confidence,
            'scores': scores
        }

    def analyze_batch(self, texts, include_textblob=True):
        """Analyze multiple tweets"""
        results = []
        for text in texts:
            result = self.analyze_tweet(text, include_textblob=include_textblob)
            results.append(result)
        return results

    def aggregate_results(self, results):
        """
        Aggregate sentiment analysis results for statistics
        """
        if not results:
            return {}

        sentiments = [r['sentiment'] for r in results]
        scores = [r['compound_score'] for r in results]
        confidences = [r['confidence'] for r in results]

        return {
            'total_tweets': len(results),
            'positive_count': sentiments.count('Positive'),
            'negative_count': sentiments.count('Negative'),
            'neutral_count': sentiments.count('Neutral'),
            'positive_ratio': sentiments.count('Positive') / len(results),
            'negative_ratio': sentiments.count('Negative') / len(results),
            'neutral_ratio': sentiments.count('Neutral') / len(results),
            'average_score': np.mean(scores),
            'std_score': np.std(scores),
            'average_confidence': np.mean(confidences),
            'min_score': np.min(scores),
            'max_score': np.max(scores)
        }
