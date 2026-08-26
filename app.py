import streamlit as st
import pandas as pd
import numpy as np
import os
import altair as alt

from data_generator import get_preloaded_reviews, generate_placeholder_data
from ml_pipeline import run_hyperparameter_grid
from utils import call_gemini, scrape_reviews_from_url
from prompts import COT_SENTIMENT_PROMPT, TOT_HYPERPARAMETER_PROMPT

# Set page config
st.set_page_config(
    page_title="Amazon Reviews - Generative AI & ML Tuning Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and modern typography
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    
    .main-title {
        font-size: 2.8rem;
        background: linear-gradient(135deg, #FF9900 0%, #FF5E00 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 1.8rem;
    }
    
    /* Review Card Styling */
    .review-card {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        margin-bottom: 1.2rem;
    }
    
    .product-title {
        font-weight: 700;
        font-size: 1.2rem;
        color: #1E293B;
        margin-bottom: 0.4rem;
    }
    
    .rating-stars {
        color: #F59E0B;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    
    .review-body {
        font-style: italic;
        color: #475569;
        font-size: 1rem;
        line-height: 1.5;
    }
    
    /* Sentiment Badges */
    .badge-positive {
        background-color: #DCFCE7;
        color: #166534;
        padding: 0.35rem 1rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        border: 1px solid #BBF7D0;
    }
    
    .badge-neutral {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 0.35rem 1rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        border: 1px solid #FDE68A;
    }
    
    .badge-negative {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 0.35rem 1rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        border: 1px solid #FCA5A5;
    }
    
    /* Thought Trees (ToT) Cards */
    .tot-node {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border: 1px solid #E2E8F0;
        border-left: 6px solid #FF5E00;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    .tot-header {
        font-weight: 700;
        color: #1E293B;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Quick Tips */
    .instruction-tip {
        background-color: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-radius: 10px;
        padding: 1rem;
        color: #0369A1;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Main Titles
st.markdown("<h1 class='main-title'>Amazon Reviews Generative AI Project</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Integrating Few-Shot Chain-of-Thought Sentiment Analysis and Tree-of-Thought Hyperparameter Tuning</p>", unsafe_allow_html=True)

# Session state setup
if "api_key" not in st.session_state:
    st.session_state.api_key = os.environ.get("GEMINI_API_KEY", "")

# Check dataset presence
train_exists = os.path.exists("train.csv")
test_exists = os.path.exists("test.csv")

# Sidebar configuration
st.sidebar.markdown("### 🔑 API Authentication")
api_key_input = st.sidebar.text_input(
    "Enter Gemini API Key",
    value=st.session_state.api_key,
    type="password",
    help="Get a key from Google AI Studio. Leave empty to check your local system .env file."
)
if api_key_input:
    st.session_state.api_key = api_key_input

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Status")
if train_exists and test_exists:
    # Estimate size in MB
    train_size_mb = os.path.getsize("train.csv") / (1024 * 1024)
    test_size_mb = os.path.getsize("test.csv") / (1024 * 1024)
    
    # Check if they are the huge files or placeholders
    if train_size_mb > 5.0:
        st.sidebar.success(f"⚡ Live Kaggle Dataset Detected!\n- train.csv: {train_size_mb:.1f} MB\n- test.csv: {test_size_mb:.1f} MB")
    else:
        st.sidebar.info(f"📁 Local placeholder files in use:\n- train.csv: {train_size_mb:.2f} MB\n- test.csv: {test_size_mb:.2f} MB\n\nDrop the Kaggle train/test CSVs here to use the full data.")
else:
    st.sidebar.warning("📁 No dataset files found. The app will generate placeholder files automatically upon execution.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📝 About the Tasks")
st.sidebar.info(
    "**Task 1: Sentiment-with-CoT**\n"
    "Uses Few-Shot Chain-of-Thought (CoT) prompting to categorize reviews into positive, neutral, or negative, "
    "showing explicit intermediate reasoning steps.\n\n"
    "**Task 2: ToT Parameter Selection**\n"
    "Trains models on a sample of the train.csv dataset, measures validation accuracy, fitting times, and overfitting gaps. "
    "A Tree-of-Thought agent evaluates bias-variance, training cost, and selects the optimal hyperparameters."
)

st.sidebar.markdown("---")
st.sidebar.markdown("⚙️ **System Status**")
if st.session_state.api_key:
    st.sidebar.success("Gemini API Key configured")
else:
    st.sidebar.warning("Gemini API Key missing! Enter in sidebar or save to ~/.env file")

# Main Page Tabs
tab1, tab2 = st.tabs([
    "🔍 Task 1: Sentiment-with-CoT Analysis", 
    "🌲 Task 2: Tree-of-Thought Parameter Selection"
])

# Helpers for Task 1
def extract_sentiment_label(cot_text):
    """
    Parses the predicted sentiment label from the LLM output.
    """
    cleaned = cot_text.lower()
    
    # Try to find standard patterns
    patterns = [
        "final label: positive", "**final label**: positive", "final label: `positive`",
        "final label: negative", "**final label**: negative", "final label: `negative`",
        "final label: neutral", "**final label**: neutral", "final label: `neutral`"
    ]
    for p in patterns:
        if p in cleaned:
            return p.split(":")[-1].replace("`", "").strip()
            
    # Regex fallback
    import re
    match = re.search(r"final label\s*:\s*\\*?([a-z]+)\\*?", cleaned)
    if match:
        label = match.group(1)
        if label in ["positive", "neutral", "negative"]:
            return label
            
    # Simple word check in final lines
    last_lines = cleaned.split("\n")[-5:]
    last_text = " ".join(last_lines)
    if "positive" in last_text:
        return "positive"
    elif "negative" in last_text:
        return "negative"
    elif "neutral" in last_text:
        return "neutral"
        
    return "unknown"

# TAB 1: SENTIMENT WITH COT
with tab1:
    st.markdown("### Customer Review Sentiment Analysis")
    st.markdown(
        "<div class='instruction-tip'><strong>How to test:</strong> Select an e-commerce review from our preloaded library, "
        "scrape reviews from any live store/blog URL, or enter a custom review. Then click analyze to trigger "
        "the Chain-of-Thought prompt.</div>", 
        unsafe_allow_html=True
    )
    
    input_method = st.radio(
        "Choose Review Source:",
        ["Preloaded Library", "Web Scraper", "Write Your Own Review"],
        horizontal=True
    )
    
    selected_review_text = ""
    selected_product_name = ""
    selected_rating = 5
    
    if input_method == "Preloaded Library":
        preloaded_list = get_preloaded_reviews()
        review_options = [f"#{r['id']} - {r['product']} ({r['sentiment'].capitalize()})" for r in preloaded_list]
        selected_idx = st.selectbox("Select a review:", range(len(review_options)), format_func=lambda x: review_options[x])
        
        selected_review = preloaded_list[selected_idx]
        selected_review_text = selected_review["review_text"]
        selected_product_name = selected_review["product"]
        selected_rating = selected_review["rating"]
        
    elif input_method == "Web Scraper":
        scrape_url = st.text_input("Enter product/restaurant review page URL:", "https://news.ycombinator.com/")
        scrape_button = st.button("Scrape Customer Reviews")
        
        if "scraped_reviews" not in st.session_state:
            st.session_state.scraped_reviews = []
            
        if scrape_button:
            with st.spinner("Analyzing website and extracting reviews..."):
                reviews, err = scrape_reviews_from_url(scrape_url)
                if err:
                    st.warning(err)
                    st.session_state.scraped_reviews = get_preloaded_reviews()
                else:
                    st.success(f"Successfully scraped {len(reviews)} reviews!")
                    st.session_state.scraped_reviews = reviews
                    
        if st.session_state.scraped_reviews:
            scraped_options = [f"Review #{r['id']} - {r['product']}" for r in st.session_state.scraped_reviews]
            sel_scraped_idx = st.selectbox(
                "Select a scraped review:", 
                range(len(scraped_options)), 
                format_func=lambda x: scraped_options[x]
            )
            selected_review = st.session_state.scraped_reviews[sel_scraped_idx]
            selected_review_text = selected_review["review_text"]
            selected_product_name = selected_review["product"]
            selected_rating = selected_review.get("rating", 3)
            
    else: # Write Your Own
        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            selected_review_text = st.text_area(
                "Write review text here:",
                value="The wireless charger is beautiful and does charge my phone fast. But the cord it comes with is only 1 foot long, which is useless. It also gets very warm during use, which concerns me.",
                height=120
            )
        with col_c2:
            selected_product_name = st.text_input("Product Name:", "Fast Qi Wireless Charger")
            selected_rating = st.slider("Rating (Stars):", 1, 5, 3)
            
    # Display chosen review card
    if selected_review_text:
        st.markdown("#### Selected Review Card")
        stars = "★" * selected_rating + "☆" * (5 - selected_rating)
        st.markdown(f"""
        <div class='review-card'>
            <div class='product-title'>📦 {selected_product_name}</div>
            <div class='rating-stars'>{stars} ({selected_rating}/5 stars)</div>
            <div class='review-body'>"{selected_review_text}"</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Analyze Button
        analyze_btn = st.button("🚀 Analyze Sentiment with Chain-of-Thought")
        
        if analyze_btn:
            if not st.session_state.api_key:
                st.error("Please configure your Gemini API Key in the sidebar or local .env file first!")
            else:
                with st.spinner("Generating Chain-of-Thought reasoning from Gemini..."):
                    full_prompt = COT_SENTIMENT_PROMPT.format(
                        product_name=selected_product_name,
                        review_text=selected_review_text
                    )
                    
                    try:
                        cot_response = call_gemini(full_prompt, st.session_state.api_key)
                        sentiment = extract_sentiment_label(cot_response)
                        
                        st.markdown("### CoT Analysis Results")
                        col_r1, col_r2 = st.columns([1, 2])
                        
                        with col_r1:
                            st.markdown("#### Predicted Sentiment")
                            if sentiment == "positive":
                                st.markdown("<span class='badge-positive'>🟢 Positive Sentiment</span>", unsafe_allow_html=True)
                            elif sentiment == "neutral":
                                st.markdown("<span class='badge-neutral'>🟡 Neutral Sentiment</span>", unsafe_allow_html=True)
                            elif sentiment == "negative":
                                st.markdown("<span class='badge-negative'>🔴 Negative Sentiment</span>", unsafe_allow_html=True)
                            else:
                                st.markdown(f"<span class='badge-neutral'>⚪ Unknown: {sentiment.capitalize()}</span>", unsafe_allow_html=True)
                                
                            st.markdown("---")
                            st.write("**Analysis Execution Status:** Successfully generated via Chain-of-Thought Prompting.")
                            
                        with col_r2:
                            st.write("**Intermediate Reasoning Steps (Chain-of-Thought):**")
                            st.markdown(cot_response)
                            
                    except Exception as e:
                        st.error(f"Error during API execution: {e}")

# TAB 2: TOT PARAMETER SELECTION
with tab2:
    st.markdown("### Choosing Hyperparameters with Tree-of-Thought")
    st.markdown(
        "<div class='instruction-tip'><strong>How to test:</strong> Train a Text Sentiment Classifier (TF-IDF + Model) "
        "on the Kaggle Amazon review database. Define the model type, select the training sample size, perform grid search cross-validation, "
        "and watch a Tree-of-Thought agent analyze accuracy, fitting costs, and overfitting indicators to select the optimal model.</div>", 
        unsafe_allow_html=True
    )
    
    col_p1, col_p2 = st.columns([1, 3])
    
    with col_p1:
        st.markdown("#### Grid Search Parameters")
        model_type_sel = st.selectbox(
            "Select ML Algorithm:",
            ["LogisticRegression", "RandomForest"]
        )
        
        sample_size = st.slider(
            "Select Training Sample Size (nrows from train.csv):",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100,
            help="Limits row counts to ensure fitting remains responsive. 1000 reviews recommended for fast execution."
        )
        
        if model_type_sel == "LogisticRegression":
            st.info(
                "**Parameter Space (8 configurations):**\n"
                "- C (regularization): [0.01, 0.1, 1.0, 10.0]\n"
                "- Solver: ['lbfgs', 'saga']"
            )
        else:
            st.info(
                "**Parameter Space (18 configurations):**\n"
                "- Estimators: [10, 50, 100]\n"
                "- Max Depth: [3, 10, None]\n"
                "- Min Samples Split: [2, 10]"
            )
            
        run_grid_search = st.button("🏋️ Run Grid Search Cross-Validation")
        
    # Store results in session state
    if "grid_results" not in st.session_state:
        st.session_state.grid_results = None
        st.session_state.trained_model_type = ""
        st.session_state.tot_analysis = ""
        st.session_state.trained_sample_size = 0
        
    with col_p2:
        st.markdown("#### Grid Search Execution")
        if run_grid_search:
            with st.spinner(f"Running cross-validation on {sample_size} review text vectors from train.csv..."):
                results_df = run_hyperparameter_grid(model_type=model_type_sel, sample_size=sample_size)
                st.session_state.grid_results = results_df
                st.session_state.trained_model_type = model_type_sel
                st.session_state.trained_sample_size = sample_size
                st.session_state.tot_analysis = "" # clear past analysis
                st.success("Grid search complete!")
                
        if st.session_state.grid_results is not None:
            df = st.session_state.grid_results
            model_type = st.session_state.trained_model_type
            sz = st.session_state.trained_sample_size
            
            st.markdown(f"##### Cross-Validation Results Table (N={sz})")
            st.dataframe(df, use_container_width=True)
            
            # Interactive Charts
            st.markdown("##### Interactive Performance & Tradeoff Analysis")
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                # Plot CV Score vs Overfitting Gap
                chart1 = alt.Chart(df).mark_circle(size=80).encode(
                    x=alt.X('Overfitting Gap:Q', title='Overfitting Gap (Train - Val Acc)'),
                    y=alt.Y('CV Score (Val Acc):Q', title='Validation Accuracy (CV Score)', scale=alt.Scale(zero=False)),
                    color=alt.Color('Training Time (s):Q', scale=alt.Scale(scheme='orangered')),
                    tooltip=['Config ID', 'Parameters', 'CV Score (Val Acc)', 'Overfitting Gap', 'Training Time (s)']
                ).properties(
                    title="Bias-Variance Trade-off (Higher y, Lower x is optimal)",
                    width=400,
                    height=300
                ).interactive()
                st.altair_chart(chart1, use_container_width=True)
                
            with col_chart2:
                # Plot CV Score vs Training Time
                chart2 = alt.Chart(df).mark_circle(size=80).encode(
                    x=alt.X('Training Time (s):Q', title='Training Time (seconds)'),
                    y=alt.Y('CV Score (Val Acc):Q', title='Validation Accuracy (CV Score)', scale=alt.Scale(zero=False)),
                    color=alt.Color('Overfitting Gap:Q', scale=alt.Scale(scheme='blues')),
                    tooltip=['Config ID', 'Parameters', 'CV Score (Val Acc)', 'Overfitting Gap', 'Training Time (s)']
                ).properties(
                    title="Cost vs Performance (Efficiency Frontier)",
                    width=400,
                    height=300
                ).interactive()
                st.altair_chart(chart2, use_container_width=True)
                
            # Tree of thought button
            st.markdown("---")
            st.markdown("#### LLM Tree-of-Thought Evaluation")
            tot_btn = st.button("🌳 Evaluate Configurations via Tree-of-Thought")
            
            if tot_btn:
                if not st.session_state.api_key:
                    st.error("Please configure your Gemini API Key in the sidebar or local .env file first!")
                else:
                    with st.spinner("Analyzing grid search branches..."):
                        grid_csv_str = df.to_csv(index=False)
                        
                        full_tot_prompt = TOT_HYPERPARAMETER_PROMPT.format(
                            model_type=model_type,
                            dataset_name=f"Kaggle Amazon reviews Polarity dataset (train.csv sample size: {sz})",
                            grid_results_csv=grid_csv_str
                        )
                        
                        try:
                            tot_response = call_gemini(full_tot_prompt, st.session_state.api_key)
                            st.session_state.tot_analysis = tot_response
                        except Exception as e:
                            st.error(f"Error during API execution: {e}")
                            
            if st.session_state.tot_analysis:
                st.markdown("### ToT Reasoning Output")
                
                sections = st.session_state.tot_analysis.split("###")
                for sec in sections:
                    if not sec.strip():
                        continue
                    
                    lines = sec.strip().split("\n")
                    header = lines[0]
                    body = "\n".join(lines[1:])
                    
                    if "Thought Branch 1" in header:
                        st.markdown(f"""
                        <div class='tot-node' style='border-left-color: #3B82F6;'>
                            <div class='tot-header'>🔵 {header}</div>
                            <div style='color: #334155;'>
                        """, unsafe_allow_html=True)
                        st.markdown(body)
                        st.markdown("</div></div>", unsafe_allow_html=True)
                    elif "Thought Branch 2" in header:
                        st.markdown(f"""
                        <div class='tot-node' style='border-left-color: #EC4899;'>
                            <div class='tot-header'>💗 {header}</div>
                            <div style='color: #334155;'>
                        """, unsafe_allow_html=True)
                        st.markdown(body)
                        st.markdown("</div></div>", unsafe_allow_html=True)
                    elif "Thought Branch 3" in header:
                        st.markdown(f"""
                        <div class='tot-node' style='border-left-color: #10B981;'>
                            <div class='tot-header'>🟢 {header}</div>
                            <div style='color: #334155;'>
                        """, unsafe_allow_html=True)
                        st.markdown(body)
                        st.markdown("</div></div>", unsafe_allow_html=True)
                    elif "Thought Branch 4" in header or "Final Selection" in header:
                        st.markdown(f"""
                        <div class='tot-node' style='border-left-color: #F59E0B;'>
                            <div class='tot-header'>👑 {header}</div>
                            <div style='color: #334155;'>
                        """, unsafe_allow_html=True)
                        st.markdown(body)
                        st.markdown("</div></div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"### {header}")
                        st.markdown(body)
        else:
            st.info("Click 'Run Grid Search Cross-Validation' to start hyperparameter tuning.")
