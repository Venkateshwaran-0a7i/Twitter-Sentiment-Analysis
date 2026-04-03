"""
Text preprocessing utilities for tweet data
"""
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')


class TweetPreprocessor:
    """Preprocesses tweet text for sentiment analysis"""

    def __init__(self, remove_stopwords=False, lemmatize=False):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None

    def clean_text(self, text):
        """Remove URLs, mentions, hashtags, and other special characters"""
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove mentions (@username)
        text = re.sub(r'@\w+', '', text)

        # Remove hashtag symbol but keep the word
        text = re.sub(r'#(\w+)', r'\1', text)

        # Remove special characters and numbers (optional)
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def tokenize(self, text):
        """Tokenize text into words"""
        return word_tokenize(text)

    def remove_stop_words(self, tokens):
        """Remove stopwords from tokens"""
        if not self.remove_stopwords:
            return tokens
        return [token for token in tokens if token not in self.stop_words]

    def lemmatize_tokens(self, tokens):
        """Lemmatize tokens"""
        if not self.lemmatize or not self.lemmatizer:
            return tokens
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def preprocess(self, text, return_tokens=False):
        """Complete preprocessing pipeline"""
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        tokens = self.remove_stop_words(tokens)
        tokens = self.lemmatize_tokens(tokens)

        if return_tokens:
            return tokens
        return ' '.join(tokens)
