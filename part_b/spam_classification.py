# CT107-3-3-TXSA Part B
# Supervised Text Classification: SMS Spam Detection

import csv

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# Q1: Dataset and Exploratory Data Analysis

database = "SMSSpamCollection.csv"

# Quotation marks are part of the messages, so they must not be treated as special
data = pd.read_csv(
    database,
    sep='\t',
    header=None,
    names=['Label', 'Message'],
    quoting=csv.QUOTE_NONE
)

print("First 5 rows:")
print(data.head())

print("\nOriginal dataset shape:")
print(data.shape)

# Remove missing and duplicate records before analysis
data = data.dropna()
data = data.drop_duplicates()

data['Label'] = data['Label'].map({'ham': 'Ham', 'spam': 'Spam'})

data['Message_Length'] = data['Message'].str.len()
data['Word_Count'] = data['Message'].str.split().str.len()

print("\nDataset shape after cleaning:")
print(data.shape)

print("\nMissing values:")
print(data.isnull().sum())

print("\nClass distribution:")
print(data['Label'].value_counts())

print("\nAverage message length by label:")
print(data.groupby('Label')['Message_Length'].mean())

print("\nAverage word count by label:")
print(data.groupby('Label')['Word_Count'].mean())

data['Label'].value_counts().plot(kind='bar')
plt.title("Class Distribution")
plt.xlabel("Label")
plt.ylabel("Number of Messages")
plt.xticks(rotation=0)
plt.show()

plt.hist(data['Message_Length'], bins=30)
plt.title("Message Length Distribution")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.show()

print("\nSuggested Predictive Models:")
print("1. MultinomialNB")
print("2. LogisticRegression")
print("3. LinearSVC")
print("4. RandomForest")


# Q2: Supervised Text Classification

x = data['Message']
y = data['Label']

# Create stratified training and testing sets
X_train_text, X_test_text, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Convert the SMS messages into unigram Bag-of-Words features
cv = CountVectorizer(
    stop_words='english',
    ngram_range=(1, 1),
    token_pattern=r'[a-zA-Z0-9]{2,}'
)

# Define the four supervised classification models
models = {
    'MultinomialNB': MultinomialNB(),
    'LogisticRegression': LogisticRegression(class_weight='balanced', max_iter=1000),
    'LinearSVC': LinearSVC(class_weight='balanced', max_iter=5000),
    'RandomForest': RandomForestClassifier(class_weight='balanced', random_state=42)
}

# Join the vectorizer and each model, so the vocabulary is always built
# from the same messages that the model is trained on
pipelines = {
    name: Pipeline([('vectorizer', clone(cv)), ('model', model)])
    for name, model in models.items()
}

# Compare the models by five-fold stratified cross-validation on the training set.
# The test set is used only for the final report.
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for name, pipeline in pipelines.items():
    score = cross_val_score(
        pipeline,
        X_train_text,
        y_train,
        scoring='f1_weighted',
        cv=skf
    ).mean()

    print("\nModel:", name)
    print("Cross Validation F1 Score:", score)

    results.append([name, score])

results_df = pd.DataFrame(results, columns=['Model', 'CV F1 Score'])
results_df = results_df.sort_values(by='CV F1 Score', ascending=False)

print("\nModel Results Before Tuning:")
print(results_df.to_string(index=False))


# Q3: Hyper parameter Selection

print("\nHyperparameters Used:")

print("MultinomialNB - alpha: controls smoothing.")
print("LogisticRegression - C: controls regularization, class_weight: handles imbalance.")
print("LinearSVC - C: controls regularization, class_weight: handles imbalance.")
print("RandomForest - n_estimators: number of trees, class_weight: handles imbalance.")

param_grid = {
    'MultinomialNB': {
        'model__alpha': [0.5, 1.0, 1.5]
    },

    'LogisticRegression': {
        'model__C': [0.1, 1, 10],
        'model__class_weight': [None, 'balanced']
    },

    'LinearSVC': {
        'model__C': [0.1, 1, 10],
        'model__class_weight': [None, 'balanced']
    },

    'RandomForest': {
        'model__n_estimators': [50, 100],
        'model__class_weight': [None, 'balanced']
    }
}

tuned_results = []
best_models = {}

# Tune each model using five-fold stratified cross-validation
for name, pipeline in pipelines.items():
    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid[name],
        scoring='f1_weighted',
        cv=skf
    )

    grid.fit(X_train_text, y_train)

    print("\nModel After Tuning:", name)
    print("Best Parameters:", grid.best_params_)
    print("Best Cross Validation Score:", grid.best_score_)

    tuned_results.append([name, grid.best_params_, grid.best_score_])
    best_models[name] = grid.best_estimator_

tuned_df = pd.DataFrame(
    tuned_results,
    columns=['Model', 'Best Parameters', 'Best CV Score']
)

# Choose the best model by its cross-validation score
tuned_df = tuned_df.sort_values(by='Best CV Score', ascending=False)

print("\nModel Results After Tuning:")
print(tuned_df.to_string(index=False))


# Q4: Evaluation and Discussion

print("\nEvaluation Metrics Used:")
print("Accuracy: Overall correct predictions.")
print("Precision: How many predicted labels were correct.")
print("Recall: How many actual labels were correctly detected.")
print("F1-score: Balance between precision and recall.")
print("Confusion Matrix: Shows correct and incorrect predictions.")

print("\nFinal Evaluation of Tuned Models:")

test_scores = {}

# Evaluate the best estimator of each model on the testing set
for name, model in best_models.items():
    predicted = model.predict(X_test_text)

    test_scores[name] = f1_score(y_test, predicted, average='weighted')

    print("\nModel:", name)
    print("Test F1 Score:", test_scores[name])

    print("\nClassification Report:")
    print(classification_report(y_test, predicted))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, predicted, labels=['Ham', 'Spam'])

    cm_table = pd.DataFrame(
        cm,
        index=['Actual Ham', 'Actual Spam'],
        columns=['Predicted Ham', 'Predicted Spam']
    )

    print(cm_table)

# The test scores are only reported; they do not change the order of the models
tuned_df['Test F1 Score'] = tuned_df['Model'].map(test_scores)

best_result = tuned_df.iloc[0]

print("\nBest Model After Tuning:")
print(best_result.to_string())


# Final comparison chart for the tuned models
figure11_data = tuned_df[
    ['Model', 'Test F1 Score']
].reset_index(drop=True)

figure11_output = figure11_data.copy()
figure11_output['Test F1 Score'] = (
    figure11_output['Test F1 Score'].round(6)
)

print("\nData Used for Final Model Comparison:")
print(figure11_output.to_string(index=False))


# Final model comparison after tuning
plt.figure(figsize=(8, 5))

plt.bar(
    figure11_data['Model'],
    figure11_data['Test F1 Score']
)

plt.title("Final Model Comparison After Tuning")
plt.xlabel("Model")
plt.ylabel("Test Weighted F1-score")
plt.ylim(0.965, 0.9875)

for i, score in enumerate(figure11_data['Test F1 Score']):
    plt.text(
        i,
        score + 0.0003,
        f"{score:.4f}",
        ha='center'
    )

plt.xticks(rotation=25)
plt.tight_layout()
plt.show()

print("\nDiscussion:")
print("The models were evaluated using classification report, confusion matrix, and F1-score.")
print("The classification report shows accuracy, precision, recall, F1-score, and support.")
print("The confusion matrix shows the correct and incorrect predictions for Ham and Spam.")
print("The dataset is imbalanced because Ham messages are much higher than Spam messages.")
print("The cross-validation F1-score is used to choose the best model because it balances precision and recall.")
print("The test set is used only for the final report.")
print("Based on the results, the best model is", best_result['Model'])