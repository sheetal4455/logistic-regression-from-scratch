import math

# Dataset
X = [1,2,3,4,5,6,7,8,9,10]
Y = [0,0,0,0,1,1,1,1,1,1]

# Initialize parameters
w = 0.0
b = 0.0
learning_rate = 0.1
epochs = 1000

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Training
for _ in range(epochs):
    for x, y in zip(X, Y):
        z = w * x + b
        y_pred = sigmoid(z)
        error = y_pred - y
        w -= learning_rate * error * x
        b -= learning_rate * error

# Prediction function
def predict(x):
    prob = sigmoid(w * x + b)
    return 1 if prob >= 0.5 else 0

print("Prediction for 4 hours:", predict(4))
print("Prediction for 7 hours:", predict(7))
