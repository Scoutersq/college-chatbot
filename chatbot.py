import csv
import os
import re

import nltk
import pyttsx3
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

# Confidence thresholds
HIGH_CONFIDENCE = 0.65
LOW_CONFIDENCE = 0.4

# Domain-specific synonyms for college/education terms that WordNet misses
DOMAIN_SYNONYMS = {
    "subject": {"course", "program", "class", "module"},
    "course": {"subject", "program", "class", "module"},
    "program": {"course", "subject", "class", "module"},
    "class": {"course", "subject", "program", "module"},
    "module": {"course", "subject", "program", "class"},
    "taught": {"offered", "available", "provided"},
    "offered": {"taught", "available", "provided"},
    "available": {"offered", "provided", "taught"},
    "fee": {"cost", "price", "charge", "tuition"},
    "cost": {"fee", "price", "charge", "tuition"},
    "tuition": {"fee", "cost", "price", "charge"},
    "timing": {"schedule", "time", "hour"},
    "schedule": {"timing", "time", "hour"},
    "phone": {"contact", "number", "telephone", "call"},
    "contact": {"phone", "number", "telephone", "call"},
    "location": {"address", "place", "situated", "located"},
    "address": {"location", "place", "situated", "located"},
    "hostel": {"accommodation", "dormitory", "residence"},
    "accommodation": {"hostel", "dormitory", "residence"},
    "enroll": {"admission", "register", "join", "apply"},
    "admission": {"enroll", "register", "join", "apply"},
}


def get_synonyms(word):
    """Return a set of synonyms for a word using WordNet + domain map."""
    synonyms = set()
    # Domain-specific synonyms
    if word in DOMAIN_SYNONYMS:
        synonyms.update(DOMAIN_SYNONYMS[word])
    # WordNet synonyms
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            synonym = lemma.name().replace("_", " ").lower()
            if synonym != word:
                synonyms.add(synonym)
    return synonyms


def expand_with_synonyms(text):
    """Expand text by appending synonyms of each token."""
    tokens = word_tokenize(text)
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(get_synonyms(token))
    return " ".join(expanded)


def preprocess(text, use_synonyms=False):
    """Tokenize, remove stopwords/punctuation, and lemmatize."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    result = " ".join(tokens)
    if use_synonyms:
        result = expand_with_synonyms(result)
    return result


def load_data(csv_path):
    """Load questions and answers from the CSV file."""
    questions = []
    answers = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(row["QUESTIONS"])
            answers.append(row["ANSWERS"])
    return questions, answers


def find_best_match(user_question, vectorizer, question_vectors):
    """Find the most similar question using TF-IDF cosine similarity."""
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, question_vectors).flatten()
    best_index = similarities.argmax()
    best_score = similarities[best_index]
    return best_index, best_score


def speak(text):
    """Speak the given text using pyttsx3."""
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "chatbotexcelsheet3.csv")
    questions, answers = load_data(csv_path)

    # Preprocess all stored questions
    processed_questions = [preprocess(q) for q in questions]

    # Build TF-IDF model from the preprocessed questions
    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(processed_questions)

    print("=" * 50)
    print("     College Information Chatbot")
    print("=" * 50)
    print("Ask me anything about the college!")
    print("Type 'quit' or 'exit' to end the chat.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye! Have a great day!")
            speak("Goodbye! Have a great day!")
            break

        processed_input = preprocess(user_input, use_synonyms=True)
        best_index, best_score = find_best_match(
            processed_input, vectorizer, question_vectors
        )

        if best_score >= HIGH_CONFIDENCE:
            response = answers[best_index]
            print(f"Bot: {response}\n")
            speak(response)
        elif best_score >= LOW_CONFIDENCE:
            response = answers[best_index]
            print(
                f"Bot: I'm not fully sure, but here's what I found "
                f"(confidence: {best_score:.0%}):\n"
                f"      {response}\n"
            )
            speak(response)
        else:
            response = ("Sorry, I don't have an answer for that question. "
                        "Please try asking something related to college.")
            print(f"Bot: {response}\n")
            speak(response)


if __name__ == "__main__":
    main()