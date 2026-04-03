"""
Main Twitter Sentiment Analysis Application
"""
import pandas as pd
from preprocess import TweetPreprocessor
from sentiment_analyzer import SentimentAnalyzer
from data_handler import TwitterDataHandler
from visualizer import SentimentVisualizer


def main():
    print("=" * 60)
    print("Twitter Sentiment Analysis Tool")
    print("=" * 60)

    # Initialize components
    preprocessor = TweetPreprocessor(remove_stopwords=False, lemmatize=False)
    analyzer = SentimentAnalyzer()
    visualizer = SentimentVisualizer()

    # Load sample tweets
    print("\n📥 Loading tweets from sample_tweets.csv...")
    data_handler = TwitterDataHandler()
    df = data_handler.load_csv('sample_tweets.csv')

    if df is None or df.empty:
        print("❌ Failed to load data. Exiting.")
        return

    print(f"✅ Loaded {len(df)} tweets")

    # Get tweet column
    tweet_col = data_handler.get_tweet_column(df)
    if not tweet_col:
        print("❌ No tweet column found. Exiting.")
        return

    print(f"Using column: '{tweet_col}'")

    # Preprocess tweets
    print("\n🔄 Preprocessing tweets...")
    df['cleaned_text'] = df[tweet_col].apply(lambda x: preprocessor.clean_text(x))

    # Analyze sentiment
    print("📊 Analyzing sentiment...")
    results = analyzer.analyze_batch(df['cleaned_text'], include_textblob=True)

    # Add results to dataframe
    df['sentiment'] = [r['sentiment'] for r in results]
    df['compound_score'] = [r['compound_score'] for r in results]
    df['confidence'] = [r['confidence'] for r in results]

    # Display sample results
    print("\n📈 Sample Results (first 5 tweets):")
    print("-" * 100)
    for i, result in enumerate(results[:5]):
        print(f"\nTweet {i+1}:")
        print(f"  Original: {result['text'][:80]}...")
        print(f"  Sentiment: {result['sentiment']}")
        print(f"  Score: {result['compound_score']:.3f}")
        print(f"  Confidence: {result['confidence']:.1%}")

    # Aggregate statistics
    print("\n" + "=" * 60)
    print("SENTIMENT ANALYSIS SUMMARY")
    print("=" * 60)
    stats = analyzer.aggregate_results(results)

    print(f"\nTotal Tweets Analyzed: {stats['total_tweets']}")
    print(f"\n📊 Sentiment Breakdown:")
    print(f"  Positive: {stats['positive_count']} ({stats['positive_ratio']:.1%})")
    print(f"  Negative: {stats['negative_count']} ({stats['negative_ratio']:.1%})")
    print(f"  Neutral: {stats['neutral_count']} ({stats['neutral_ratio']:.1%})")
    print(f"\n📈 Score Statistics:")
    print(f"  Average Score: {stats['average_score']:.3f}")
    print(f"  Std Deviation: {stats['std_score']:.3f}")
    print(f"  Min Score: {stats['min_score']:.3f}")
    print(f"  Max Score: {stats['max_score']:.3f}")
    print(f"  Average Confidence: {stats['average_confidence']:.1%}")

    # Save results
    print("\n💾 Saving results...")
    output_df = df[[tweet_col, 'cleaned_text', 'sentiment', 'compound_score', 'confidence']]
    data_handler.save_results(output_df, 'sentiment_analysis_results.csv', format='csv')
    data_handler.save_results(output_df, 'sentiment_analysis_results.json', format='json')

    # Create visualizations
    print("\n📊 Creating visualizations...")

    # Sentiment distribution pie chart
    fig1 = visualizer.plot_sentiment_distribution(results)
    visualizer.save_plot(fig1, 'sentiment_distribution.png')

    # Score distribution histogram
    fig2 = visualizer.plot_score_distribution(results)
    visualizer.save_plot(fig2, 'score_distribution.png')

    # Confidence vs score scatter
    fig3 = visualizer.plot_confidence_vs_score(results)
    visualizer.save_plot(fig3, 'confidence_vs_score.png')

    # Statistics dashboard
    fig4 = visualizer.plot_statistics(stats)
    visualizer.save_plot(fig4, 'statistics_dashboard.png')

    print("\n✅ Analysis complete! Check the output files:")
    print("   - sentiment_analysis_results.csv")
    print("   - sentiment_analysis_results.json")
    print("   - sentiment_distribution.png")
    print("   - score_distribution.png")
    print("   - confidence_vs_score.png")
    print("   - statistics_dashboard.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
