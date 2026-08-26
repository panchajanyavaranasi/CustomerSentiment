# Amazon Reviews - Generative AI & Hyperparameter Tuning Dashboard

This project is a comprehensive Generative AI application addressing the **Daily Task** requirements for customer review sentiment analysis and machine learning hyperparameter selection. It is built as an interactive dashboard using **Streamlit** and **Google Gemini API**.

## Features

### Task 1: Sentiment-with-CoT from Customer Reviews
*   **Prompt Architecture**: Employs a few-shot Chain-of-Thought (CoT) prompting strategy.
*   **Explicit Step Tracing**: Guides the model to output:
    1.  Positive-sentiment phrases.
    2.  Negative-sentiment phrases.
    3.  Contradictions/mixed sentiment checks.
    4.  Final sentiment label decision (`positive`, `neutral`, `negative`) with reasoning.
*   **Diverse Sources**: Allows selecting from a library of pre-loaded reviews, scraping reviews from a custom URL, or typing an original review.

### Task 2: Tree-of-Thought Hyperparameter Tuning Selection
*   **ML Pipeline**: Extracts features from Amazon text reviews using TF-IDF and trains a classification model (`LogisticRegression` or `RandomForestClassifier`).
*   **Parameter Space**: Explores 8 configurations for Logistic Regression (C values, solvers) and 18 for Random Forest (estimators, depths, splits) with 3-fold cross-validation.
*   **Tracking Metrics**: Computes cross-validation scores, training times, and overfitting indicators (train vs. validation gap).
*   **LLM Decision Agent (ToT)**: Sends grid data to Gemini to execute a Tree-of-Thought search across:
    *   *Branch 1*: Grouping and filtering promising regions.
    *   *Branch 2*: Evaluating bias-variance tradeoffs.
    *   *Branch 3*: Balancing fitting cost (time) vs performance.
    *   *Branch 4*: Final selection of the absolute best configuration.

---

## Directory Structure

*   `app.py`: Interactive Streamlit dashboard.
*   `prompts.py`: Chain-of-Thought and Tree-of-Thought prompt templates.
*   `ml_pipeline.py`: Custom cross-validation grid search script.
*   `data_generator.py`: Generates the local reviews database (`reviews_dataset.csv`) and manages library reviews.
*   `utils.py`: Gemini client connector and HTML web scraper utility.
*   `verify.py`: Diagnostic script for testing the data and ML modules.

---

## Installation & Setup

### 1. Prerequisites
Ensure you have Python 3.11+ installed. Install the project's dependencies:
```bash
pip install streamlit scikit-learn google-generativeai python-dotenv beautifulsoup4 requests pandas numpy altair
```

### 2. Gemini API Key Configuration
To connect to Gemini, configure your API key in **one** of two ways:
*   **Option A**: Enter the key directly in the password text box inside the dashboard's sidebar.
*   **Option B (Recommended)**: Save it to your local environment file (`~/.env` or `C:\Users\admin\.env`).

#### Setup Command (Windows PowerShell):
Run the following command in PowerShell to securely write your key to `~/.env`:
```powershell
$val = Read-Host "Enter GEMINI_API_KEY"; Add-Content -Path "$HOME\.env" -Value "GEMINI_API_KEY=$val"; Write-Host "Saved to ~/.env"
```

---

## Running the Application

Start the Streamlit dashboard by running:
```bash
streamlit run app.py
```
This will automatically open the dashboard in your default web browser (usually at `http://localhost:8501`).
