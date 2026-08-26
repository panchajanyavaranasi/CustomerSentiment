import os
import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv(os.path.expanduser("~/.env"))
load_dotenv()

def get_gemini_client(api_key=None):
    """
    Initializes and returns the Gemini model with dynamic model fallbacks.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    try:
        genai.configure(api_key=key)
        
        # Candidate model aliases ordered by preference
        candidate_models = [
            "gemini-3.6-flash",
            "gemini-1.5-flash",
            "gemini-1.5-flash-latest"
        ]
        
        for model_name in candidate_models:
            try:
                model = genai.GenerativeModel(model_name)
                return model
            except Exception:
                continue
                
        # Final fallback if iterate fails
        return genai.GenerativeModel("gemini-3.6-flash")
    except Exception as e:
        print(f"Error configuring Gemini: {e}")
        return None

def call_gemini(prompt, api_key=None):
    """
    Calls the Gemini model with the specified prompt and returns its text response.
    """
    model = get_gemini_client(api_key)
    if model is None:
        raise ValueError("Gemini API Key is missing. Please set it in your environment or sidebar.")
    
    # Configure generation parameters to ensure deterministic reasoning
    generation_config = {
        "temperature": 0.1,
        "top_p": 0.95,
        "max_output_tokens": 1500,
    }
    
    response = model.generate_content(prompt, generation_config=generation_config)
    return response.text

def scrape_reviews_from_url(url):
    """
    Attempts to scrape customer reviews from a given URL.
    Includes robust fallback logic if bot protection blocks scraping.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/"
    }
    
    try:
        # Validate URL format
        if not url.startswith("http://") and not url.startswith("https://"):
            return None, "Invalid URL format. Please start with http:// or https://"
            
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return None, f"Failed to fetch webpage (HTTP Status Code: {response.status_code})"
        
        soup = BeautifulSoup(response.content, "html.parser")
        
        # Check if we were blocked by Amazon CAPTCHA
        if "amazon" in url.lower() and ("robot check" in response.text.lower() or "captcha" in response.text.lower()):
            return None, "Blocked by Amazon bot protection (CAPTCHA). Falling back to preloaded reviews."
            
        reviews = []
        
        # Target specific patterns for reviews/comments
        # 1. Search for common CSS classes
        selectors = [
            # Classes containing review text
            "review-text", "reviewtext", "comment-body", "comment-text", 
            "review_body", "reviewbody", "review-content", "user-review"
        ]
        
        candidates = []
        for sel in selectors:
            candidates.extend(soup.find_all(class_=lambda x: x and sel in x.lower()))
            
        # 2. General list items or article tags inside comment sections
        if not candidates:
            candidates.extend(soup.find_all(["article", "li"], class_=lambda x: x and ("comment" in x.lower() or "review" in x.lower())))
            
        # Extract the longest paragraph/span text from each candidate
        for block in candidates:
            texts = [p.get_text(strip=True) for p in block.find_all(["p", "span", "div"]) if len(p.get_text(strip=True)) > 25]
            if texts:
                longest_text = max(texts, key=len)
                if longest_text not in [r["review_text"] for r in reviews]:
                    reviews.append({
                        "product": "Scraped Product Item",
                        "review_text": longest_text
                    })
                    
        # 3. Last fallback: search standard paragraphs
        if not reviews:
            paragraphs = soup.find_all("p")
            for p in paragraphs:
                text = p.get_text(strip=True)
                if 70 < len(text) < 350 and any(text.lower().startswith(x) for x in ["i ", "the ", "this ", "very ", "great ", "disappointed ", "bought ", "good ", "bad "]):
                    reviews.append({
                        "product": "Scraped Product Item",
                        "review_text": text
                    })
                    if len(reviews) >= 8:
                        break
                        
        if len(reviews) >= 3:
            # Clean formatting
            for idx, r in enumerate(reviews):
                r["review_text"] = r["review_text"].replace("\n", " ").strip()
                r["id"] = idx + 1
            return reviews[:10], None
        else:
            return None, "Could not identify structured customer reviews on this page. Falling back to preloaded database."
            
    except Exception as e:
        return None, f"Scraping error: {str(e)}. Falling back to preloaded database."