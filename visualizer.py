"""
Visualization utilities for sentiment analysis results
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class SentimentVisualizer:
    """Create visualizations for sentiment analysis results"""

    def __init__(self, style='darkgrid'):
        sns.set_style(style)
        self.colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'}

    def plot_sentiment_distribution(self, results, figsize=(10, 6)):
        """Plot pie chart of sentiment distribution"""
        sentiments = [r['sentiment'] for r in results]
        counts = pd.Series(sentiments).value_counts()

        fig, ax = plt.subplots(figsize=figsize)
        colors = [self.colors.get(sentiment, '#34495e') for sentiment in counts.index]
        ax.pie(counts, labels=counts.index, autopct='%1.1f%%', colors=colors, startangle=90)
        ax.set_title('Sentiment Distribution', fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig

    def plot_score_distribution(self, results, figsize=(12, 6)):
        """Plot histogram of compound sentiment scores"""
        scores = [r['compound_score'] for r in results]

        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(scores, bins=30, color='#3498db', edgecolor='black', alpha=0.7)
        ax.axvline(x=0.05, color='green', linestyle='--', linewidth=2, label='Positive threshold')
        ax.axvline(x=-0.05, color='red', linestyle='--', linewidth=2, label='Negative threshold')
        ax.set_xlabel('Compound Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Sentiment Scores', fontsize=16, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        return fig

    def plot_confidence_vs_score(self, results, figsize=(10, 6)):
        """Plot scatter of confidence vs compound score"""
        scores = [r['compound_score'] for r in results]
        confidences = [r['confidence'] for r in results]
        sentiments = [r['sentiment'] for r in results]

        fig, ax = plt.subplots(figsize=figsize)
        colors_list = [self.colors.get(s, '#34495e') for s in sentiments]

        ax.scatter(scores, confidences, c=colors_list, alpha=0.6, s=100, edgecolors='black')
        ax.set_xlabel('Compound Score', fontsize=12)
        ax.set_ylabel('Confidence', fontsize=12)
        ax.set_title('Confidence vs Sentiment Score', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def plot_statistics(self, aggregate_stats, figsize=(14, 8)):
        """Plot comprehensive statistics"""
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # Sentiment counts
        sentiments = ['Positive', 'Negative', 'Neutral']
        counts = [
            aggregate_stats['positive_count'],
            aggregate_stats['negative_count'],
            aggregate_stats['neutral_count']
        ]
        colors = [self.colors.get(s, '#34495e') for s in sentiments]

        axes[0, 0].bar(sentiments, counts, color=colors, edgecolor='black', alpha=0.8)
        axes[0, 0].set_title('Sentiment Counts', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Count')

        # Sentiment ratios
        ratios = [
            aggregate_stats['positive_ratio'],
            aggregate_stats['negative_ratio'],
            aggregate_stats['neutral_ratio']
        ]
        axes[0, 1].bar(sentiments, ratios, color=colors, edgecolor='black', alpha=0.8)
        axes[0, 1].set_title('Sentiment Ratios', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Ratio')

        # Score statistics
        score_stats = [
            aggregate_stats['min_score'],
            aggregate_stats['average_score'],
            aggregate_stats['max_score']
        ]
        axes[1, 0].bar(['Min Score', 'Avg Score', 'Max Score'], score_stats,
                       color=['#e74c3c', '#3498db', '#2ecc71'], edgecolor='black', alpha=0.8)
        axes[1, 0].set_title('Score Statistics', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Score')

        # Summary text
        summary_text = f"""
        Total Tweets: {aggregate_stats['total_tweets']}
        Avg Confidence: {aggregate_stats['average_confidence']:.2%}
        Std Dev: {aggregate_stats['std_score']:.3f}
        """
        axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].axis('off')

        plt.tight_layout()
        return fig

    def save_plot(self, fig, filepath):
        """Save figure to file"""
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filepath}")
