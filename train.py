import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def train_car_model():
    # 1. Generate Synthetic Data for Car Prices
    # Year (2010-2024), Mileage (1000-200000), EngineSize (1.0-5.0), BrandPremium (1-5)
    np.random.seed(42)
    n_samples = 500
    
    year = np.random.randint(2010, 2025, n_samples)
    mileage = np.random.randint(1000, 200000, n_samples)
    engine_size = np.random.choice([1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0], n_samples)
    brand_premium = np.random.choice([1, 2, 3, 4, 5], n_samples)
    
    # Simple car price formula + noise
    # Base value based on year, minus depreciation per mile, plus engine and brand premium
    base_price = (year - 2000) * 1000
    depreciation = mileage * 0.05
    engine_val = engine_size * 2000
    brand_val = brand_premium * 3000
    
    price = base_price - depreciation + engine_val + brand_val + np.random.normal(0, 1000, n_samples)
    # Ensure no negative prices
    price = np.maximum(price, 2000)
    
    df = pd.DataFrame({
        'Year': year,
        'Mileage': mileage,
        'EngineSize': engine_size,
        'BrandPremium': brand_premium,
        'Price': price
    })
    
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. MLflow Experiment Tracking
    mlflow.set_experiment("Car_Price_Prediction")
    
    with mlflow.start_run():
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        model.fit(X_train, y_train)
        
        # Log Metrics
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        mlflow.log_param("n_estimators", 100)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2_score", r2)
        mlflow.sklearn.log_model(model, "car_price_model")
        
        print(f"✅ Model trained. R2: {r2:.4f}, MSE: {mse:.2f}")

if __name__ == "__main__":
    train_car_model()
