import numpy as np
import matplotlib.pyplot as plt


# Load training data (assuming the first column is labels)
train_data = np.loadtxt('D:\\bvmnist\\train.csv', delimiter=',', skiprows=1)
X_train = train_data[:, 1:]
y_train = train_data[:, 0]

# Load test data (assuming no labels in test.csv)
X_test = np.loadtxt('D:\\bvmnist\\test.csv', delimiter=',', skiprows=1)

# Normalize pixel values to [0, 1]
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# One-hot encoding for y_train
def one_hot_encode(y, num_classes):
    one_hot = np.zeros((y.size, num_classes))
    one_hot[np.arange(y.size), y.astype(int)] = 1
    return one_hot

y_train_encoded = one_hot_encode(y_train, 10)

# Define the neural network architecture
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
    
    def relu(self, Z):
        return np.maximum(0, Z)

    def softmax(self, Z):
        exp_values = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)
    
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2
    
    def backward(self, X, y_true, learning_rate=0.01):
        m = X.shape[0]
        
        # Gradient of loss w.r.t Z2
        dZ2 = self.A2 - y_true
        dW2 = (1/m) * np.dot(self.A1.T, dZ2)
        db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        
        # Gradient of loss w.r.t Z1
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * (self.Z1 > 0) #ReLU derivative
        dW1 = (1/m) * np.dot(X.T, dZ1)
        db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)
        
        # Update weights and biases
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
    
    def compute_loss(self, y_pred, y_true):
        m = y_true.shape[0]
        log_probs = -np.log(y_pred[range(m), y_true.argmax(axis=1)])
        loss = np.sum(log_probs) / m
        return loss

    def predict(self, X):
        A2 = self.forward(X)
        return np.argmax(A2, axis=1)
    
    def compute_accuracy(self, y_pred, y_true):
        predictions = np.argmax(y_pred, axis=1)
        true_labels = np.argmax(y_true, axis=1)
        accuracy = np.mean(predictions == true_labels)
        return accuracy

# Initialize the neural network
input_size = 784  # 28x28 pixels
hidden_size = 64  # No of hidden layers
output_size = 10  # Digits 0-9

nn = NeuralNetwork(input_size, hidden_size, output_size)

# Training the neural network
epochs = 50
learning_rate = 0.05
batch_size = 64

for epoch in range(epochs):
    # Shuffle the data
    permutation = np.random.permutation(X_train.shape[0])
    X_train_shuffled = X_train[permutation]
    y_train_shuffled = y_train_encoded[permutation]
    
    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_train_shuffled[i:i+batch_size]
        y_batch = y_train_shuffled[i:i+batch_size]
        
        # Forward pass
        y_pred_batch = nn.forward(X_batch)
        
        # Backward pass (update weights)
        nn.backward(X_batch, y_batch, learning_rate)
    
    # After each epoch, calculate and print the loss and accuracy
    y_pred_train = nn.forward(X_train)
    loss = nn.compute_loss(y_pred_train, y_train_encoded)
    accuracy = nn.compute_accuracy(y_pred_train, y_train_encoded)
    print(f'Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}, Accuracy: {accuracy:.4f}')

# Testing the neural network (prediction)
y_test_pred = nn.predict(X_test)

# Visualize some test predictions
def visualize_predictions(X_test, y_test_pred, num_samples=10):
    plt.figure(figsize=(10, 5))

    for i in range(num_samples):
        # Reshape the flat 784-pixel data into 28x28 for visualization
        image = X_test[i].reshape(28, 28)
        
        # Display the image
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(image, cmap='gray')
        plt.title(f"Pred: {y_test_pred[i]}")
        plt.axis('off')

    plt.show()

# Visualize the first 5 predictions
visualize_predictions(X_test, y_test_pred, num_samples=10)
