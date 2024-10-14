import joblib
import pandas as pd
import time
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import sys
import os

from data_preprocessing import generate_training_data
from model_training import my_train_val_test_split
from submission_generation import generate_submission

# Import .csv
train_data = pd.read_csv("./data/X_train.csv")

# Preprocessing
X, y = generate_training_data(train_data)

def validate_knn_regression(X_train, y_train, X_val, y_val, k=range(1, 5)):
    results = []
    best_rmse = float('inf') 
    best_model = None 
    best_k = float('inf')

    for neighbors in k:
        for scaling in [True, False]:
            if scaling:
                knn_model = Pipeline([
                    ("scaler", StandardScaler()),  # Feature scaling
                    ("knn", MultiOutputRegressor(KNeighborsRegressor(n_neighbors=neighbors, n_jobs=-1))),
                ])
                scaling_label = "with_scaler"
            else:
                knn_model = Pipeline([
                    ("knn", MultiOutputRegressor(KNeighborsRegressor(n_neighbors=neighbors, n_jobs=-1))),
                ])
                scaling_label = "without_scaler"
            

            # Training time
            start_train = time.time()
            knn_model.fit(X_train, y_train)
            train_time = time.time() - start_train
            
            # Inference time
            start_inference = time.time()
            y_pred = knn_model.predict(X_val)
            inference_time = time.time() - start_inference
            
            rmse = mean_squared_error(y_val, y_pred) ** 0.5
            
            results.append({
                'k': neighbors,
                'scaling': scaling_label,
                'RMSE': rmse,
                'train_time': train_time,
                'inference_time': inference_time
            })
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = knn_model
                best_k = neighbors
            
            print(f"k={neighbors} ({scaling_label}): RMSE={rmse:.4f}, Train Time={train_time:.4f}s, Inference Time={inference_time:.4f}s")
    
    return pd.DataFrame(results), best_model, best_rmse, best_k

# Data splitting
X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y)

knn_results, best_model, best_rmse, best_k = validate_knn_regression(X_train, Y_train, X_val, Y_val, k=range(1, 16))

print(knn_results)

# Display the model with the best overall RMSE
print(f"Best model: {best_model} with RMSE={best_rmse:.4f}")

# generate_submission(best_model)
