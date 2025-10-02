import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

# 1. Load and Prepare the Dataset
# Load the breast cancer dataset
cancer = datasets.load_breast_cancer()
X = cancer.data
y = cancer.target

# For visualization purposes, we'll reduce the data to 2 dimensions using PCA.
# First, scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Split the 2D data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.3, random_state=42)

# Function to visualize the decision boundary
def plot_decision_boundary(X, y, model, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolors='k')
    plt.title(title)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()

# 2. Train an SVM with a Linear Kernel
print("Training Linear SVM...")
linear_svm = SVC(kernel='linear', random_state=42)
linear_svm.fit(X_train, y_train)
plot_decision_boundary(X_train, y_train, linear_svm, 'Linear SVM Decision Boundary')

# 3. Train an SVM with an RBF Kernel
print("Training RBF SVM...")
rbf_svm = SVC(kernel='rbf', random_state=42)
rbf_svm.fit(X_train, y_train)
plot_decision_boundary(X_train, y_train, rbf_svm, 'RBF SVM Decision Boundary')

# 4. Tune Hyperparameters (C and gamma) for the RBF SVM
print("\nTuning hyperparameters for RBF SVM...")
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001]
}

# 5. Use Cross-Validation to Evaluate Performance
# GridSearchCV performs cross-validation internally
grid_search = GridSearchCV(SVC(kernel='rbf', random_state=42), param_grid, refit=True, verbose=2, cv=5)
grid_search.fit(X_train, y_train)

# Best parameters found
print(f"\nBest hyperparameters found: {grid_search.best_params_}")

# Evaluate the best model on the test set
best_svm = grid_search.best_estimator_
y_pred = best_svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy of the tuned RBF SVM on the test set: {accuracy:.4f}")

# Visualize the decision boundary of the tuned model
plot_decision_boundary(X_train, y_train, best_svm, 'Tuned RBF SVM Decision Boundary')
