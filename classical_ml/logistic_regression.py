import numpy as np

class LogisticRegressionScratch:
    def __init__(self, learning_rate = 0.01, n_iters = 1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []
    
    def sigmoid(self, z):
        return 1/(1 + np.exp(-z))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros((n_features, 1))
        self.bias = 0.0
        for _ in range(self.n_iters):
            y_preds = self.sigmoid(X@self.weights + self.bias)
            error = y_preds - y
            dw = (X.T @ error)/n_samples
            db = np.sum(error)/n_samples
            class_1_cost = y * np.log(y_preds + 1e-9)
            class_0_cost = (1-y) * np.log(1 - y_preds + 1e-9)
            log_loss = -np.mean(class_1_cost + class_0_cost)
            self.weights -= self.lr*dw
            self.bias -= self.lr*db
            self.loss_history.append(log_loss)
        return self.loss_history

    def predict(self, X):
        y_preds = self.sigmoid(X@self.weights + self.bias)
        return (y_preds >= 0.5).astype(int)

if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
    from sklearn.metrics import accuracy_score

    # Added flip_y=0.1 to introduce noise so weights don't explode to infinity
    X, y = make_classification(n_samples=100, n_features=3, n_informative=2, n_redundant=1, n_classes=2, flip_y=0.1, random_state=42)
    y = y.reshape(-1, 1)

    # Train your scratch model (increased learning rate to catch up to sklearn faster)
    model_scratch = LogisticRegressionScratch(learning_rate=0.1, n_iters=5000)
    loss = model_scratch.fit(X, y)
    preds_scratch = model_scratch.predict(X)

    # Train sklearn model (Fixed the warning by using C=np.inf)
    model_sklearn = SklearnLogisticRegression(C=np.inf)
    model_sklearn.fit(X, y.ravel())
    preds_sklearn = model_sklearn.predict(X)

    # Validation Checks
    print("--- VALIDATION RESULTS ---")
    print(f"Scratch Weights:\n{model_scratch.weights.flatten()}")
    print(f"Sklearn Weights:\n{model_sklearn.coef_.flatten()}")
    print(f"Difference in Weights: {np.abs(model_scratch.weights.flatten() - model_sklearn.coef_.flatten()).max():.5f}")
    
    print(f"\nScratch Accuracy: {accuracy_score(y, preds_scratch) * 100}%")
    print(f"Sklearn Accuracy: {accuracy_score(y, preds_sklearn) * 100}%")