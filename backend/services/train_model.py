import os
import re
import math
import random
from collections import Counter
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

FEATURE_NAMES = [
    "length",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "has_crypto_keywords",
    "has_bot_keywords",
    "has_promo_keywords",
    "has_trailing_digits",
    "max_consonants",
    "entropy",
    "has_image",
    "platform_instagram",
    "platform_x",
    "platform_facebook"
]

def calculate_entropy(s: str) -> float:
    """Calculates Shannon entropy of string to detect random gibberish usernames."""
    if not s:
        return 0.0
    entropy = 0.0
    for val in Counter(s).values():
        p = val / len(s)
        entropy -= p * math.log2(p)
    return entropy

def extract_features(username: str, platform: str, url: str, has_image: bool) -> dict:
    """
    Extracts 14 numeric/binary features from basic profile scan parameters
    for machine learning classification.
    """
    cleaned_name = username.lower().strip("@")
    length = len(cleaned_name)
    if length == 0:
        length = 1  # Avoid division by zero
        
    digits = sum(1 for c in cleaned_name if c.isdigit())
    digit_ratio = digits / length
    special_chars = sum(1 for c in cleaned_name if c in ['_', '.', '-'])
    
    crypto_keywords = ["crypto", "moon", "elon", "togo", "coin", "trade", "rich", "invest"]
    bot_keywords = ["bot", "spam", "follow", "free", "gift", "giveaway", "mod", "cheat", "hack"]
    promo_keywords = ["sale", "promo", "deal", "discount", "shop", "price", "buy", "coupon"]
    
    has_crypto = int(any(k in cleaned_name for k in crypto_keywords))
    has_bot = int(any(k in cleaned_name for k in bot_keywords))
    has_promo = int(any(k in cleaned_name for k in promo_keywords))
    
    has_trailing_digits = int(bool(re.search(r'\d{3,}$', cleaned_name)))
    
    consonants = "bcdfghjklmnpqrstvwxyz"
    max_consonants = 0
    curr_consonants = 0
    for char in cleaned_name:
        if char in consonants:
            curr_consonants += 1
            max_consonants = max(max_consonants, curr_consonants)
        else:
            curr_consonants = 0
            
    entropy = calculate_entropy(cleaned_name)
    
    platform_lower = platform.lower()
    is_ig = int("instagram" in platform_lower)
    is_x = int(platform_lower == "x" or "twitter" in platform_lower)
    is_fb = int("facebook" in platform_lower)
    
    has_img = int(has_image)
    
    return {
        "length": length,
        "digit_count": digits,
        "digit_ratio": digit_ratio,
        "special_char_count": special_chars,
        "has_crypto_keywords": has_crypto,
        "has_bot_keywords": has_bot,
        "has_promo_keywords": has_promo,
        "has_trailing_digits": has_trailing_digits,
        "max_consonants": max_consonants,
        "entropy": entropy,
        "has_image": has_img,
        "platform_instagram": is_ig,
        "platform_x": is_x,
        "platform_facebook": is_fb
    }

def generate_synthetic_dataset(num_samples: int = 5000) -> pd.DataFrame:
    """
    Generates a realistic dataset of social media profile scan parameters
    belonging to three categories:
      0: Genuine (Low risk)
      1: Suspicious (Medium risk, e.g. marketing/stock photos)
      2: Fake/Bot (High risk, e.g. crypto spam, gibberish names, bot networks)
    """
    print(f"Generating synthetic dataset of {num_samples} samples...")
    random.seed(42)
    np.random.seed(42)
    
    first_names = ["john", "sarah", "david", "clara", "james", "emily", "michael", "jessica", "robert", "lisa", 
                   "william", "ashley", "daniel", "jennifer", "matthew", "amanda", "joseph", "melissa", "andrew", "stephanie",
                   "vignesh", "rahul", "amit", "priya", "ananya", "raj", "sanjay", "arjun", "neha", "divya"]
    last_names = ["smith", "jones", "miller", "davis", "garcia", "rodriguez", "wilson", "martinez", "anderson", "taylor", 
                  "thomas", "hernandez", "moore", "martin", "jackson", "thompson", "white", "lopez", "lee", "gonzalez",
                  "kumar", "singh", "patel", "sharma", "verma", "reddy", "nair", "gupta", "das", "joshi"]
    hobbies = ["travels", "cooks", "photos", "fitness", "nature", "books", "coffee", "music", "art", "tech", 
               "dev", "design", "hiking", "gardening", "gamer", "coder", "writer", "baker", "runner", "yogi"]
    
    promo_words = ["deals", "discounts", "sale", "promo", "shop", "store", "outlets", "cheap", "offers", "coupon"]
    crypto_words = ["crypto", "moon", "elon", "coin", "trade", "rich", "invest", "yield", "btc", "eth", "airdrop"]
    bot_words = ["bot", "spam", "follow", "free", "gift", "giveaway", "mod", "hack", "boost", "followers"]
    
    gibberish_chars = "abcdefghijklmnopqrstuvwxyz1234567890"
    
    data = []
    
    # 35% Genuine (Class 0)
    num_genuine = int(num_samples * 0.35)
    for _ in range(num_genuine):
        platform = random.choice(["Instagram", "X", "Facebook"])
        delim1 = random.choice(["_", ".", "", "-"])
        delim2 = random.choice(["_", ".", "", "-"])
        style = random.randint(0, 5)
        if style == 0:
            username = f"{random.choice(first_names)}{delim1}{random.choice(last_names)}"
        elif style == 1:
            username = f"{random.choice(first_names)}{delim1}{random.choice(hobbies)}"
        elif style == 2:
            username = f"{random.choice(hobbies)}{delim1}{random.choice(last_names)}"
        elif style == 3:
            # Genuine accounts can have birth years or random 2-4 digits at the end
            rand_digits = random.choice([
                random.randint(1, 99), 
                random.randint(1970, 2012), 
                random.randint(1000, 9999)
            ])
            username = f"{random.choice(first_names)}{delim1}{random.choice(last_names)}{delim2}{rand_digits}"
        elif style == 4:
            # First name + digits (e.g. vignesh3093, vignesh_3093)
            rand_digits = random.choice([
                random.randint(1, 99), 
                random.randint(1970, 2012), 
                random.randint(1000, 9999)
            ])
            username = f"{random.choice(first_names)}{delim1}{rand_digits}"
        else:
            # Last name + digits
            rand_digits = random.choice([
                random.randint(1, 99), 
                random.randint(1970, 2012), 
                random.randint(1000, 9999)
            ])
            username = f"{random.choice(last_names)}{delim1}{rand_digits}"

        # Add leading or trailing underscores/dots occasionally (e.g., _vignesh_3093)
        if random.random() < 0.2:
            username = "_" + username
        if random.random() < 0.15:
            username = username + "_"
        if random.random() < 0.1:
            username = "." + username
        if random.random() < 0.1:
            username = username + "."

        # Add @ prefix occasionally
        if random.random() < 0.2:
            username = "@" + username
            
        url = f"https://{platform.lower().replace(' ', '')}.com/{username.strip('@')}"
        has_image = random.random() < 0.95  # Genuine users almost always have profile pictures
        
        features = extract_features(username, platform, url, has_image)
        features["label"] = 0
        data.append(features)
        
    # 30% Suspicious (Class 1)
    num_suspicious = int(num_samples * 0.30)
    for _ in range(num_suspicious):
        platform = random.choice(["Instagram", "X", "Facebook"])
        delim1 = random.choice(["_", ".", "", "-"])
        delim2 = random.choice(["_", ".", "", "-"])
        style = random.randint(0, 2)
        if style == 0:
            username = f"{random.choice(first_names)}{delim1}{random.choice(promo_words)}{delim2}{random.randint(10, 99)}"
        elif style == 1:
            username = f"{random.choice(promo_words)}{delim1}{random.choice(hobbies)}"
        else:
            username = f"{random.choice(last_names)}{delim1}agent{delim2}{random.randint(100, 999)}"
            
        # Add @ prefix occasionally
        if random.random() < 0.2:
            username = "@" + username
            
        url = f"https://{platform.lower().replace(' ', '')}.com/{username.strip('@')}"
        has_image = random.random() < 0.75  # Promo accounts might have stock photos or logos
        
        features = extract_features(username, platform, url, has_image)
        features["label"] = 1
        data.append(features)
        
    # 35% Fake/Bot (Class 2)
    num_fake = num_samples - num_genuine - num_suspicious
    for _ in range(num_fake):
        platform = random.choice(["Instagram", "X", "Facebook"])
        delim1 = random.choice(["_", ".", "", "-"])
        delim2 = random.choice(["_", ".", "", "-"])
        style = random.randint(0, 3)
        if style == 0:
            # Crypto keywords (numbers optional)
            num_part = f"{random.randint(9, 999)}" if random.random() < 0.5 else ""
            if random.random() < 0.4:
                username = f"{random.choice(crypto_words)}{delim1}{random.choice(crypto_words)}{delim2}{random.choice(crypto_words)}{num_part}"
            else:
                username = f"{random.choice(crypto_words)}{delim1}{random.choice(crypto_words)}{num_part}"
        elif style == 1:
            # Bot/Follower spam (numbers optional)
            num_part = f"{delim2}{random.randint(100, 9999)}" if random.random() < 0.5 else ""
            username = f"free{delim1}{random.choice(bot_words)}{num_part}"
        elif style == 2:
            # Gibberish string
            gibberish_len = random.randint(6, 12)
            username = "".join(random.choice(gibberish_chars) for _ in range(gibberish_len))
        else:
            # Lots of digits
            username = f"user{random.randint(10000000, 99999999)}"
            
        # Add @ prefix occasionally
        if random.random() < 0.2:
            username = "@" + username
            
        url = f"https://{platform.lower().replace(' ', '')}.com/{username.strip('@')}"
        has_image = random.random() < 0.40  # Bots often have no image or generic scrapers
        
        features = extract_features(username, platform, url, has_image)
        features["label"] = 2
        data.append(features)
        
    return pd.DataFrame(data)

def train_classifier():
    """Trains the RandomForest model on synthetic data and saves it."""
    df = generate_synthetic_dataset(num_samples=5000)
    
    X = df[FEATURE_NAMES]
    y = df["label"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel training completed successfully! Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Genuine (0)", "Suspicious (1)", "Fake/Bot (2)"]))
    
    # Print Feature Importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    print("\nFeature Importances:")
    for f in range(X.shape[1]):
        print(f"{f + 1}. {FEATURE_NAMES[indices[f]]}: {importances[indices[f]]:.4f}")
        
    # Save model and meta information
    dest_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(dest_dir, "profile_classifier.joblib")
    
    payload = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "accuracy": acc,
        "timestamp": pd.Timestamp.now().isoformat()
    }
    
    joblib.dump(payload, model_path)
    print(f"\nSaved trained model payload to: {model_path}")

if __name__ == "__main__":
    train_classifier()
