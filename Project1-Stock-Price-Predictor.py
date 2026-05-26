import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def main():
    print("Fetching stock data...")
    # Fetch historical data for Apple Inc. (AAPL)
    ticker = "AAPL"
    stock_data = yf.download(ticker, start="2020-01-01", end="2023-01-01")
    
    # We will use 'Open', 'High', 'Low', and 'Volume' to predict the 'Close' price
    # Note: For real trading, using future data or unlagged data has lookahead bias, 
    # but for a basic linear regression demonstration, this is standard.
    features = ['Open', 'High', 'Low', 'Volume']
    target = 'Close'
    
    df = stock_data[features + [target]].dropna()
    
    X = df[features]
    y = df[target]
    
    # Split the dataset into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training the Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    predictions = model.predict(X_test)
    
    # Evaluate the model
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    
    print("\n--- Model Evaluation ---")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R-squared (R2 Score): {r2:.4f}")
    
    # Visualize the results
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, predictions, alpha=0.5, color='blue', label='Predicted vs Actual')
    
    # Plot perfect prediction line
    max_val = max(y_test.max().item(), predictions.max().item()) if hasattr(y_test.max(), 'item') else max(y_test.max(), predictions.max())
    min_val = min(y_test.min().item(), predictions.min().item()) if hasattr(y_test.min(), 'item') else min(y_test.min(), predictions.min())

    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Perfect Prediction')
    
    plt.title(f"{ticker} Stock Price Prediction - Linear Regression")
    plt.xlabel("Actual Close Price")
    plt.ylabel("Predicted Close Price")
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig("Project1_Prediction_Plot.png")
    print("\nPlot saved as 'Project1_Prediction_Plot.png'.")
    
    # plt.show() # Uncomment this line to view the plot interactively

if __name__ == "__main__":
    main()
