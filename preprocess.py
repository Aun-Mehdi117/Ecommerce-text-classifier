import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()                            # lowercase
    text = re.sub(r"<.*?>", " ", text)                  # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URLs
    text = re.sub(r"[^a-z\s]", " ", text)               # punctuation, digits, symbols
    tokens = text.split()                               # tokenize
    tokens = [lemmatizer.lemmatize(w)                   # lemmatize
              for w in tokens
              if w not in stop_words and len(w) > 2]    # stopwords, very short tokens
    return " ".join(tokens)
