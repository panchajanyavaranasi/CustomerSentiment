import pandas as pd
import random
import os

def get_preloaded_reviews():
    """
    Returns a list of 10 high-fidelity, diverse customer reviews for Task 1 sentiment analysis.
    """
    return [
        {
            "id": 1,
            "product": "Sony WH-1000XM5 Wireless Headphones",
            "rating": 5,
            "review_text": "These noise-canceling headphones are absolute magic! The sound quality is incredibly crisp, with deep but balanced bass. The active noise canceling blocks out my noisy office entirely. Battery life easily lasts me a whole week of commuting. Extremely comfortable to wear for hours.",
            "sentiment": "positive"
        },
        {
            "id": 2,
            "product": "Eufy RoboVac 11S",
            "rating": 2,
            "review_text": "Extremely disappointed. The vacuum cleaner worked fine for the first two weeks, but then it started making a loud grinding noise and kept getting stuck on my low-pile rug. The dustbin is tiny and needs emptying every 10 minutes. Customer service was unhelpful and refused a refund. Avoid this!",
            "sentiment": "negative"
        },
        {
            "id": 3,
            "product": "Minimalist Leather Wallet",
            "rating": 3,
            "review_text": "The wallet is decent. It fits about 5 cards comfortably, and the leather feels genuine. However, the card slots are very tight, making it hard to pull out cash or ID quickly. Also, the brown color is much darker than what was advertised in the photos. It's okay, but not perfect.",
            "sentiment": "neutral"
        },
        {
            "id": 4,
            "product": "Anker PowerCore 26800 Portable Charger",
            "rating": 5,
            "review_text": "A lifesaver for travelers! I took this charger on a 5-day camping trip and it kept my iPhone and iPad fully charged the entire time. It is a bit heavy, but that is expected for such a massive capacity. Charges up fast and the dual ports are super convenient.",
            "sentiment": "positive"
        },
        {
            "id": 5,
            "product": "Ceramic Nonstick Frying Pan",
            "rating": 1,
            "review_text": "Absolute garbage. Supposed to be non-stick, but everything stuck to it on the very first use, even with butter. I tried cleaning it gently as per instructions, but the ceramic coating is already chipping off. It is thin, light, heats unevenly, and burns food easily. Waste of money.",
            "sentiment": "negative"
        },
        {
            "id": 6,
            "product": "Ergonomic Office Mesh Chair",
            "rating": 3,
            "review_text": "Mixed feelings about this chair. The mesh back is cool and the lumbar support is excellent, which helped my back pain. However, the seat cushion is way too hard and feels like sitting on a wooden bench after an hour. Assembly instructions were also missing from the box. Good back support, but uncomfortable seat.",
            "sentiment": "neutral"
        },
        {
            "id": 7,
            "product": "Logitech MX Master 3S Mouse",
            "rating": 5,
            "review_text": "The best mouse I have ever owned. The scroll wheel is super smooth and fast, and the ergonomic shape fits my hand perfectly. The customization options in the software are endless and let me set up gestures for my video editing workflow. Worth every single penny.",
            "sentiment": "positive"
        },
        {
            "id": 8,
            "product": "Instant Pot Duo 7-in-1 Pressure Cooker",
            "rating": 4,
            "review_text": "Really speeds up dinner prep! I have made stews, rice, and even yogurt in this. It functions beautifully and is easy to clean. The only minor complaint is that the silicone sealing ring absorbs food odors very strongly and is hard to deodorize. Otherwise, it is a fantastic appliance.",
            "sentiment": "positive"
        },
        {
            "id": 9,
            "product": "Stainless Steel Hydration Flask (32oz)",
            "rating": 2,
            "review_text": "It keeps water cold for a long time, but it leaks constantly from the lid. If it tilts in my backpack, my laptop and books get soaked. I tried tightening the cap, but the seal is just poor. Disappointed because the insulation is actually good, but the leak makes it unusable.",
            "sentiment": "negative"
        },
        {
            "id": 10,
            "product": "Smart LED Light Bulb (RGB)",
            "rating": 3,
            "review_text": "The colors are bright and the bulb fits standard sockets perfectly. Setting it up on my Wi-Fi was relatively simple. But the companion app is buggy, loses connection frequently, and requires me to power-cycle the bulb to get it working again. It's okay when it works, but frustrates me daily.",
            "sentiment": "neutral"
        }
    ]

def generate_placeholder_data(train_path="train.csv", test_path="test.csv", num_train=200, num_test=50):
    """
    Generates placeholder train and test files in case the massive Kaggle dataset is not loaded.
    Matches the Kaggle schema: polarity (1=negative, 2=positive), title, text.
    """
    products = [
        "Wireless Headphones", "Robot Vacuum", "Leather Wallet", "Portable Charger",
        "Nonstick Frying Pan", "Ergonomic Office Chair", "Wireless Mouse", "Pressure Cooker",
        "Stainless Steel Flask", "Smart LED Bulb", "Bluetooth Speaker", "Coffee Maker",
        "Fitness Tracker", "Mechanical Keyboard", "USB-C Hub"
    ]
    
    pos_phrases = [
        "is absolutely fantastic", "works like a charm", "highly recommend this product",
        "best purchase I have made this year", "stunning performance and quality", "very satisfied with this purchase",
        "exceeded my expectations", "super easy to set up and use", "durable and long-lasting",
        "sleek design and great functionality", "excellent value for money", "lasts a long time"
    ]
    
    neg_phrases = [
        "is total waste of money", "stopped working after two days", "terrible customer support",
        "poor build quality and materials", "heavily overpriced for what it offers", "feels cheap and flimsy",
        "keeps breaking and malfunctioning", "very disappointed with this item", "does not work as advertised",
        "leaks and causes a huge mess", "uncomfortable and painful to use", "extremely difficult to set up"
    ]

    random.seed(42)
    
    for path, size in [(train_path, num_train), (test_path, num_test)]:
        data = []
        for i in range(size):
            prod = random.choice(products)
            # Kaggle reviews are binary (1 for negative, 2 for positive)
            polarity = random.choice([1, 2])
            
            if polarity == 2: # Positive
                p1 = random.choice(pos_phrases)
                p2 = random.choice(pos_phrases)
                while p1 == p2:
                    p2 = random.choice(pos_phrases)
                title = f"Great {prod}"
                text = f"This {prod} {p1}. It is very reliable and {p2}. Glad I bought it."
            else: # Negative
                p1 = random.choice(neg_phrases)
                p2 = random.choice(neg_phrases)
                while p1 == p2:
                    p2 = random.choice(neg_phrases)
                title = f"Disappointing {prod}"
                text = f"This {prod} {p1}. I tried contacting support but it was a {p2}. Would not buy again."
                
            data.append({
                "polarity": polarity,
                "title": title,
                "text": text
            })
            
        df = pd.DataFrame(data)
        df.to_csv(path, index=False)
        print(f"Generated placeholder dataset at {path} ({size} rows).")

if __name__ == "__main__":
    generate_placeholder_data()
