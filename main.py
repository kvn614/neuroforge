from neural_network import NeuralNetwork
import numpy as np

# Example usage
if __name__ == '__main__':
    # Define a simple neural network
    layers = [
        {'type': 'dense', 'weights': np.random.rand(2, 2), 'bias': np.zeros((2,))},
        {'type': 'relu'},
        {'type': 'dense', 'weights': np.random.rand(2, 1), 'bias': np.zeros((1,))}
    ]
    nn = NeuralNetwork(layers)

    # Train the network
    inputs = np.random.rand(100, 2)
    targets = np.random.rand(100, 1)
    nn.train(inputs, targets)