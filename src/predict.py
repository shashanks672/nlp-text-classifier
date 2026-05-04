import pickle 
from preprocess import clean_text

model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))

def predict(message):
    cleaned = clean_text(message)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)
    return 'spam' if prediction[0] == 1 else 'ham'

#test 
print(predict("Congratulations! You've won a free ticket to the Bahamas! Call now!"))
print(predict("Hey, are we still on for lunch tomorrow?"))
