"""
Simple test script for sentiment analysis functionality
"""
import sys

def test_basic_functionality():
    """Test basic sentiment analysis without visualizations"""
    try:
        print("Testing imports...")
        from preprocess import TweetPreprocessor
        from sentiment_analyzer import SentimentAnalyzer
        from data_handler import TwitterDataHandler
        print("✅ All imports successful!")

        print("\nTesting preprocessor...")
        preprocessor = TweetPreprocessor()
        test_tweet = "I love this! @user check out http://example.com #awesome"
        cleaned = preprocessor.clean_text(test_tweet)
        print(f"Original: {test_tweet}")
        print(f"Cleaned: {cleaned}")
        print("✅ Preprocessing works!")

        print("\nTesting sentiment analyzer...")
        analyzer = SentimentAnalyzer()

        test_tweets = [
            "I absolutely love this! Amazing!",
            "This is terrible, worst experience ever.",
            "It's okay, nothing special."
        ]

        results = analyzer.analyze_batch(test_tweets, include_textblob=True)

        for i, result in enumerate(results, 1):
            print(f"\n Tweet {i}: {result['text'][:40]}...")
            print(f"   Sentiment: {result['sentiment']}")
            print(f"   Score: {result['compound_score']:.3f}")
            print(f"   Confidence: {result['confidence']:.1%}")

        print("\n✅ Sentiment analysis works!")

        print("\nTesting statistics aggregation...")
        stats = analyzer.aggregate_results(results)
        print(f"Positive: {stats['positive_ratio']:.1%}")
        print(f"Negative: {stats['negative_ratio']:.1%}")
        print(f"Neutral: {stats['neutral_ratio']:.1%}")
        print(f"Average Score: {stats['average_score']:.3f}")
        print("✅ Statistics aggregation works!")

        print("\n" + "="*60)
        print("ALL TESTS PASSED! ✅")
        print("="*60)

        return True

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_functionality()
    sys.exit(0 if success else 1)
