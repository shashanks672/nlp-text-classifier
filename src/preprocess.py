import re  # used to remove symbols/numbers using patterns
import nltk  # NLP library
from nltk.corpus import stopwords  # provides common useless words like "is", "the"
from nltk.stem import WordNetLemmatizer  # converts words to base form

nltk.download('stopwords')  # download stopwords list
nltk.download('wordnet')  # download dictionary for lemmatization

# Create lemmatizer object and stopword set for fast lookup
lemmatizer = WordNetLemmatizer() 
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()  # convert text to lowercase
    text = re.sub(r'[^a-z]', ' ', text)  # remove everything except letters
    words = text.split()  # split sentence into words
    words = [w for w in words if w not in stop_words]  # remove common useless words
    words = [lemmatizer.lemmatize(w) for w in words]  # convert words to base form
    return " ".join(words)  # join words back into a cleaned sentence