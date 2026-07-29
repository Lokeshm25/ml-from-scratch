import numpy as np

class MLPScratch:
    def __init__(self, input_size, hidden_size, output_size, learning_rate = 0.01, n_iters = 1000):
        self.lr = learning_rate
        self.n_iters = n_iters

        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

        self.loss_history = []

    def relu(self, Z):
        return np.maximum(0, Z)

    def sigmoid(self, Z):
        return 1/(1+ np.exp(-Z))

    def relu_derivative(self, Z):
        return (Z>0).astype(float)

    def fit(self, X, y):
        samples, features = X.shape
        for _ in range(self.n_iters):
            Z1 = X@self.W1 + self.b1
            A1 = self.relu(Z1)

            Z2 = A1@self.W2 + self.b2
            A2 = self.sigmoid(Z2)

            dZ2 = A2 - y
            dW2 = (A1.T @ dZ2)/samples
            db2 = np.sum(dZ2, axis=0, keepdims=True)/samples

            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * self.relu_derivative(Z1)
            dW1 = (X.T @ dZ1)/samples
            db1 = np.sum(dZ1, axis=0, keepdims=True)/samples

            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2

            class_1_cost = y * np.log(A2 + 1e-9)
            class_0_cost = (1-y) * np.log(1 - A2 + 1e-9)
            loss = -np.mean(class_0_cost + class_1_cost)
            self.loss_history.append(loss)

    def predict(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)

        Z2 = A1 @ self.W2 + self.b2
        A2 = self.sigmoid(Z2)
        return (A2 >= 0.5).astype(int)


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score

    # Generate slightly complex synthetic data
    X, y = make_classification(n_samples=200, n_features=3, n_informative=3, n_redundant=0, n_classes=2, random_state=42)
    y = y.reshape(-1, 1)

    # Train your scratch model (3 input features, 4 hidden neurons, 1 output)
    model_scratch = MLPScratch(input_size=3, hidden_size=4, output_size=1, learning_rate=0.1, n_iters=5000)
    model_scratch.fit(X, y)
    preds_scratch = model_scratch.predict(X)

    # Train sklearn model (Forcing it to use standard Gradient Descent with no momentum)
    model_sklearn = MLPClassifier(
        hidden_layer_sizes=(4,), 
        activation='relu', 
        solver='sgd',          # Standard Stochastic Gradient Descent
        learning_rate_init=0.1, 
        max_iter=5000, 
        momentum=0.0,          # Turn off momentum
        batch_size=X.shape[0], # Force full-batch training to match your code
        random_state=42
    )
    model_sklearn.fit(X, y.ravel())
    preds_sklearn = model_sklearn.predict(X)

    # Validation Checks
    print("--- VALIDATION RESULTS ---")
    print("Note: Weights are not compared due to random initialization symmetry in Neural Networks.\n")
    
    print(f"Scratch Accuracy: {accuracy_score(y, preds_scratch) * 100:.1f}%")
    print(f"Sklearn Accuracy: {accuracy_score(y, preds_sklearn) * 100:.1f}%\n")

    # Check if loss decreased
    if model_scratch.loss_history[0] > model_scratch.loss_history[-1]:
        print(f"Success: Loss successfully decreased from {model_scratch.loss_history[0]:.4f} to {model_scratch.loss_history[-1]:.4f}")
    else:
        print("Error: Loss did not decrease. Check your backpropagation calculus (chain rule math).")