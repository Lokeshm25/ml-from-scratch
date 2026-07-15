import numpy as np

class LinearRegressionScratch:
    def __init__(self, learning_rate = 0.01, n_iters = 1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros((n_features, 1))
        self.bias = 0.0
        for _ in range(self.n_iters):
            y_preds = X@self.weights + self.bias
            error = y_preds - y
            dw = (X.T @ error)/n_samples
            db = np.sum(error)/n_samples
            self.weights -= self.lr*dw
            self.bias -= self.lr*db
            self.loss_history.append(np.mean(error**2))
        return self.loss_history

    def predict(self, X):
        y_preds = X@self.weights + self.bias
        return y_preds

if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression as SklearnLinearRegression

    # Generate synthetic data
    X, y = make_regression(n_samples=100, n_features=3, noise=10, random_state=42)
    y = y.reshape(-1, 1) # Ensure correct column vector shape

    # Train your scratch model
    model_scratch = LinearRegressionScratch(learning_rate=0.01, n_iters=2000)
    loss = model_scratch.fit(X, y)
    preds_scratch = model_scratch.predict(X)

    # Train sklearn model
    model_sklearn = SklearnLinearRegression()
    model_sklearn.fit(X, y)
    preds_sklearn = model_sklearn.predict(X)

    # Validation Checks
    print("--- VALIDATION RESULTS ---")
    print(f"Scratch Weights:\n{model_scratch.weights.flatten()}")
    print(f"Sklearn Weights:\n{model_sklearn.coef_.flatten()}")
    print(f"Difference in Weights: {np.abs(model_scratch.weights.flatten() - model_sklearn.coef_.flatten()).max():.5f}")
    # print(f"Loss history of scratch: {loss}")
    
    # Check if loss decreased
    if model_scratch.loss_history[0] > model_scratch.loss_history[-1]:
        print("Success: Loss consistently decreased over time.")
    else:
        print("Error: Loss did not decrease. Check your gradient subtraction sign.")