import pandas as pd
import numpy as np
import time
import warnings
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
import os

from data_generator import generate_placeholder_data

def run_hyperparameter_grid(train_path="train.csv", test_path="test.csv", model_type="LogisticRegression", sample_size=1000):
    """
    Loads train.csv, combines title + text, and runs custom cross-validation
    on a sample of the data.
    """
    # Create placeholder files if they do not exist
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        generate_placeholder_data(train_path, test_path, num_train=1200, num_test=300)
    
    # Load dataset with limited rows for speed
    try:
        df = pd.read_csv(train_path, nrows=sample_size)
    except Exception as e:
        print(f"Error reading {train_path}: {e}")
        # Try loading with fallback encoding
        df = pd.read_csv(train_path, nrows=sample_size, encoding="latin-1")

    # Combine Title and Text
    X = (df["title"].fillna("") + " " + df["text"].fillna("")).values
    y = df["polarity"].values  # labels: 1 = negative, 2 = positive
    
    # Vectorize reviews using TF-IDF
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    X_tfidf = vectorizer.fit_transform(X)
    
    # Define hyperparameter grids
    if model_type == "LogisticRegression":
        grid = []
        for C in [0.01, 0.1, 1.0, 10.0]:
            for solver in ["lbfgs", "saga"]:
                grid.append({"C": C, "solver": solver})
    elif model_type == "RandomForest":
        grid = []
        for n_estimators in [10, 50, 100]:
            for max_depth in [3, 10, None]:
                for min_samples_split in [2, 10]:
                    grid.append({
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "min_samples_split": min_samples_split
                    })
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    
    results = []
    
    for idx, params in enumerate(grid):
        train_accs = []
        val_accs = []
        fit_times = []
        
        for train_idx, val_idx in kf.split(X_tfidf):
            X_train, X_val = X_tfidf[train_idx], X_tfidf[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Instantiate model
            if model_type == "LogisticRegression":
                model = LogisticRegression(
                    C=params["C"],
                    solver=params["solver"],
                    max_iter=300,
                    random_state=42
                )
            else:
                model = RandomForestClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_split=params["min_samples_split"],
                    random_state=42
                )
                
            # Measure fit time
            start_time = time.time()
            model.fit(X_train, y_train)
            fit_time = time.time() - start_time
            fit_times.append(fit_time)
            
            # Predict
            train_preds = model.predict(X_train)
            val_preds = model.predict(X_val)
            
            train_accs.append(accuracy_score(y_train, train_preds))
            val_accs.append(accuracy_score(y_val, val_preds))
            
        mean_train_acc = np.mean(train_accs)
        mean_val_acc = np.mean(val_accs)
        mean_fit_time = np.mean(fit_times)
        overfitting_gap = mean_train_acc - mean_val_acc
        
        param_desc = ", ".join([f"{k}={v}" for k, v in params.items()])
        
        result_row = {
            "Config ID": idx + 1,
            "Parameters": param_desc,
            "CV Score (Val Acc)": round(mean_val_acc, 4),
            "Train Score": round(mean_train_acc, 4),
            "Overfitting Gap": round(overfitting_gap, 4),
            "Training Time (s)": round(mean_fit_time, 6)
        }
        # Expand hyperparameters as individual columns
        for k, v in params.items():
            result_row[k] = v
            
        results.append(result_row)
        
    results_df = pd.DataFrame(results)
    # Sort by validation accuracy descending, then training time ascending
    results_df = results_df.sort_values(
        by=["CV Score (Val Acc)", "Training Time (s)"],
        ascending=[False, True]
    ).reset_index(drop=True)
    
    return results_df

if __name__ == "__main__":
    # Test pipeline
    df_results = run_hyperparameter_grid(model_type="LogisticRegression", sample_size=500)
    print(df_results.head())
