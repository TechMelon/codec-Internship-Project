import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re

def clean_tweet(tweet):
    """
    Utility function to clean the text in a tweet by removing 
    links and special characters using regex.
    """
    # Remove URLs
    tweet = re.sub(r'http\S+|www\S+|https\S+', '', tweet, flags=re.MULTILINE)
    # Remove user @ references and '#' from tweet
    tweet = re.sub(r'\@\w+|\#','', tweet)
    return tweet.strip()

def main():
    print("Initializing Sentiment Analysis Project...")
    
    # Download VADER lexicon for sentiment analysis
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        print("Downloading VADER lexicon...")
        nltk.download('vader_lexicon', quiet=True)

    analyzer = SentimentIntensityAnalyzer()

    # Sample "Twitter" Dataset
    tweets_data = [
        "I absolutely love the new features in this update! Great job team! 🚀",
        "This is the worst customer service I have ever experienced. Very disappointed. 😡",
        "The product works fine, exactly as described. Nothing special.",
        "So excited for the upcoming event this weekend! 🎉",
        "My app keeps crashing every time I try to open it. Please fix this bug asap!!",
        "Just had a normal day at work, nothing much happened.",
        "Wow, the new design is stunning and so easy to use! Highly recommended."
    ]

    df = pd.DataFrame(tweets_data, columns=['Original_Tweet'])

    # Clean the tweets
    print("Cleaning tweets...")
    df['Cleaned_Tweet'] = df['Original_Tweet'].apply(clean_tweet)

    # Analyze sentiment
    print("Analyzing sentiment...")
    def get_sentiment(text):
        scores = analyzer.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            return 'Positive'
        elif compound <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    df['Sentiment_Score'] = df['Cleaned_Tweet'].apply(lambda x: analyzer.polarity_scores(x)['compound'])
    df['Sentiment_Label'] = df['Cleaned_Tweet'].apply(get_sentiment)

    # Display results
    print("\n--- Sentiment Analysis Results ---\n")
    for index, row in df.iterrows():
        print(f"Tweet: {row['Original_Tweet']}")
        print(f"Score: {row['Sentiment_Score']:.4f} --> Label: {row['Sentiment_Label']}")
        print("-" * 50)
        
    print("\nSummary:")
    print(df['Sentiment_Label'].value_counts())

if __name__ == "__main__":
    main()
