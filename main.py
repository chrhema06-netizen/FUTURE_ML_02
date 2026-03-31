import pandas as pd
import re
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("cleaned_customer_support_tickets.csv")
# Category Pie Chart
df['Category'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title("Category Distribution (Pie Chart)")
plt.ylabel('')
plt.show()
df.columns = df.columns.str.strip()  # removes accidental leading/trailing spaces

print("Columns:", df.columns)  # DEBUG

df['Category'].value_counts().plot(kind='bar')
plt.title("Ticket Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.show()

df['Priority'].value_counts().plot(kind='bar')
plt.title("Priority Distribution")
plt.xlabel("Priority")
plt.ylabel("Count")
plt.show()

# -------------------------------
# Text cleaning function
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------------
# Apply cleaning
# -------------------------------
df['clean_text'] = df['Ticket_Text'].apply(clean_text)

# -------------------------------
# Features & Labels
# -------------------------------
X = df['clean_text']
y_category = df['Category']
y_priority = df['Priority']

# -------------------------------
# Train-test split
# -------------------------------
X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = train_test_split(
    X, y_category, y_priority, test_size=0.2, random_state=42
)

# -------------------------------
# Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_features=5000)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# -------------------------------
# Models
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC(kernel='linear')
}

accuracies = {}

for name, model in models.items():
    model.fit(X_train, y_cat_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_cat_test, preds)
    accuracies[name] = acc
    plt.bar(accuracies.keys(), accuracies.values())
    plt.title("Model Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=30)
    plt.show()
    print(f"{name}: {acc:.2f}")

best_model = None
best_score = 0

for name, model in models.items():
    model.fit(X_train, y_cat_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_cat_test, preds)

    if acc > best_score:
        best_score = acc
        best_model = model

print("Best Model:", best_model)    

# -------------------------------
# Graph
# -------------------------------
plt.bar(accuracies.keys(), accuracies.values())
plt.title("Model Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

# -------------------------------
# Best model (choose manually)
# -------------------------------
best_cat_model = LogisticRegression(max_iter=500)
best_cat_model.fit(X_train, y_cat_train)

best_pri_model = LogisticRegression(max_iter=500)
best_pri_model.fit(X_train, y_pri_train)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_pred = best_cat_model.predict(X_test)

cm = confusion_matrix(y_cat_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# Prediction function
# -------------------------------
def predict_ticket(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])

    category = best_model.predict(text_vec)[0]
    priority = best_pri_model.predict(text_vec)[0]

    return category, priority

# -------------------------------
# Test prediction
# -------------------------------
print(predict_ticket("My payment failed and money was deducted"))