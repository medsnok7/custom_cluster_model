import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(2)
df = pd.read_csv("dataset.csv")
#print the shape of the dataframe
print(df.shape)
#print the first 5 rows in the dataframe
print(f" first 5 rows : {df.head()}")

#print the distribution of the target series
print(f"distribution of target values: {df['target'].value_counts()}")

#visualize the distribution of the input target 
plt.scatter(df['x1'], df['x2'], c=df['target'].values.reshape(200,), s=40, cmap=plt.cm.Spectral)
plt.title('Distribution of the target variable')
plt.show()

#prepare the train data (X1 X2) and label (Target) for the training
X = df[['x1','x2']].values.T
Y = df['target'].values.reshape(1,-1)
print(f"the input shape: {X.shape}, the output shape:{Y.shape}")

#X shape is (2,200) we get the training samples by shape[1] 
m=X.shape[1]
print(f"number of samples: {m}")

#setting the hyperparameters which we can modify to improve the training

n_x = 2                    # No. of neurons in first layer
n_h = 10                   # No. of neurons in hidden layer
n_y = 1                    # No. of neurons in output layer

#number of epochs
num_of_iters = 1000
#the learning rate which we will use in the step in the backpropagation
learning_rate = 0.3

#define the activation function sigmoid for non linear distribution
def sigmoid(z):
    return 1/(1 + np.exp(-z))

# Initialize random weigth & bias parameters
def initialize_parameters(n_x, n_h, n_y):
    W1 = np.random.randn(n_h, n_x) # (10 , 2)
    b1 = np.zeros((n_h, 1)) # (10 , 1)
    W2 = np.random.randn(n_y, n_h) # (1 , 10)
    b2 = np.zeros((n_y, 1)) # (1, 1)


    parameters = {
        "W1": W1,
        "b1" : b1,
        "W2": W2,
        "b2" : b2
      }
    return parameters
param=initialize_parameters(2,10,1)
print(f"shape of : \n W1 {param['W1'].shape}, b2 {param['b1'].shape}, W2 {param['W2'].shape}, b2 {param['b2'].shape}")
#Function for forward propagation
def forward_prop(X, parameters):
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]

    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)
    cache = {
      "A1": A1,
      "A2": A2
    }
    return A2, cache
# Function to calculate the loss
def calculate_cost(A2, Y):
    cost = -np.sum(np.multiply(Y, np.log(A2)) +  np.multiply(1-Y, np.log(1-A2)))/m
    cost = np.squeeze(cost)
    return cost
# Function for back-propagation
def backward_prop(X, Y, cache, parameters):
    A1 = cache["A1"]
    A2 = cache["A2"]

    W2 = parameters["W2"]

    dZ2 = A2 - Y
    dW2 = np.dot(dZ2, A1.T)/m
    db2 = np.sum(dZ2, axis=1, keepdims=True)/m
    dZ1 = np.multiply(np.dot(W2.T, dZ2), 1-np.power(A1, 2))
    dW1 = np.dot(dZ1, X.T)/m
    db1 = np.sum(dZ1, axis=1, keepdims=True)/m

    grads = {
    "dW1": dW1,
    "db1": db1,
    "dW2": dW2,
    "db2": db2
    }

    return grads

# Function to update the weigth & bias parameters
def update_parameters(parameters, grads, learning_rate):
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]

    dW1 = grads["dW1"]
    db1 = grads["db1"]
    dW2 = grads["dW2"]
    db2 = grads["db2"]

    W1 = W1 - learning_rate*dW1
    b1 = b1 - learning_rate*db1
    W2 = W2 - learning_rate*dW2
    b2 = b2 - learning_rate*db2

    new_parameters = {
    "W1": W1,
    "W2": W2,
    "b1" : b1,
    "b2" : b2
    }

    return new_parameters
# Define the Model
def model(X, Y, n_x, n_h, n_y, num_of_iters, learning_rate,display_loss=False):
    #initialize random weights and biases
    parameters = initialize_parameters(n_x, n_h, n_y)
    #go through the train data num_of_iters time 
    for i in range(0, num_of_iters+1):
        #calculate the predicted output
        a2, cache = forward_prop(X, parameters)
        #calculate the error between the predicted and desired output
        cost = calculate_cost(a2, Y)
        #calculate the gradient/derivative of each weight and bias
        grads = backward_prop(X, Y, cache, parameters)
        #update the old weights and biases 
        parameters = update_parameters(parameters, grads, learning_rate)
        #print the loss each 100 samples
        if display_loss:
            if(i%100 == 0):
                print('Cost after iteration# {:d}: {:f}'.format(i, cost))

    return parameters

#train the model
trained_parameters = model(X, Y, n_x, n_h, n_y, num_of_iters, learning_rate,display_loss=True)


# Define function for prediction
def predict(parameters, X):
    A2, cache = forward_prop(X,parameters)
    predictions = A2 > 0.5
    
    return predictions


# Define function to plot the decision boundary
def plot_decision_boundary(model, X, y):
    # Set min and max values and give it some padding
    x_min, x_max = X[0, :].min() - 1, X[0, :].max() + 1
    y_min, y_max = X[1, :].min() - 1, X[1, :].max() + 1
    h = 0.01
    # Generate a grid of points with distance h between them
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    # Predict the function value for the whole grid
    Z = model(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    # Plot the contour and training examples
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral)
    plt.ylabel('x2')
    plt.xlabel('x1')
    plt.scatter(X[0, :], X[1, :], c=y.reshape(200,), cmap=plt.cm.Spectral)
plot_decision_boundary(lambda x: predict(trained_parameters, x.T), X, Y)
plt.show()

#plot the the decision boundary each time the hidden layer size is changed 
plt.figure(figsize=(15, 10))
hidden_layer_sizes = [1, 2, 3, 5, 10,20]
for i, n_h in enumerate(hidden_layer_sizes):
    plt.subplot(2, 3, i+1)
    plt.title('Hidden Layer of size %d' % n_h)
    #return the model parameters after training
    parameters = model(X, Y, n_x, n_h, n_y, num_of_iters, learning_rate)
    #plot the decision boundary for the hidden layer i
    plot_decision_boundary(lambda x: predict(parameters, x.T), X, Y)
plt.show()
