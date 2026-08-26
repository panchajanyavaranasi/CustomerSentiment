import os
import pandas as pd
from data_generator import generate_placeholder_data, get_preloaded_reviews
from ml_pipeline import run_hyperparameter_grid

def test_data_generation():
    print("Testing data generation...")
    train_file = "train.csv"
    test_file = "test.csv"
    if os.path.exists(train_file):
        os.remove(train_file)
    if os.path.exists(test_file):
        os.remove(test_file)
        
    generate_placeholder_data(train_file, test_file, num_train=100, num_test=30)
    assert os.path.exists(train_file), "train.csv file was not created!"
    assert os.path.exists(test_file), "test.csv file was not created!"
    
    df_train = pd.read_csv(train_file)
    assert len(df_train) == 100, f"Expected 100 reviews, got {len(df_train)}"
    assert list(df_train.columns) == ["polarity", "title", "text"], f"Columns mismatch: {df_train.columns}"
    print("[OK] Data generation test passed successfully!")

def test_preloaded_reviews():
    print("Testing preloaded reviews...")
    reviews = get_preloaded_reviews()
    assert len(reviews) == 10, f"Expected 10 preloaded reviews, got {len(reviews)}"
    for r in reviews:
        assert "id" in r
        assert "product" in r
        assert "rating" in r
        assert "review_text" in r
        assert "sentiment" in r
    print("[OK] Preloaded reviews test passed successfully!")

def test_ml_pipeline():
    print("Testing ML pipeline execution...")
    results_df = run_hyperparameter_grid(
        train_path="train.csv", 
        test_path="test.csv", 
        model_type="LogisticRegression", 
        sample_size=80
    )
    assert isinstance(results_df, pd.DataFrame), "Results should be a pandas DataFrame"
    assert len(results_df) == 8, f"Expected 8 LogisticRegression configs, got {len(results_df)}"
    required_cols = ["Config ID", "Parameters", "CV Score (Val Acc)", "Train Score", "Overfitting Gap", "Training Time (s)"]
    for col in required_cols:
        assert col in results_df.columns, f"Missing column: {col}"
    print("[OK] ML pipeline test passed successfully!")

if __name__ == "__main__":
    try:
        test_data_generation()
        test_preloaded_reviews()
        test_ml_pipeline()
        print("\nAll local tests completed successfully! Ready for dashboard deployment.")
    except Exception as e:
        print(f"\n[FAIL] Verification failed: {e}")
        exit(1)
