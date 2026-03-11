import csv
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "chatbotexcelsheet.csv")
    questions, answers = load_data(csv_path)

    # Build TF-IDF model from the stored questions
    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(questions)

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
            break

        best_index, best_score = find_best_match(
            user_input, vectorizer, question_vectors
        )

        if best_score > 0.3:
            print(f"Bot: {answers[best_index]}\n")
        else:
            print(
                "Bot: Sorry, I don't have an answer for that question. "
                "Please try asking something else.\n"
            )


if __name__ == "__main__":
    main()
