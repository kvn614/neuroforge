import numpy as np
from typing import List, Dict

class NeuralNetwork:
    def __init__(self, layers: List[Dict], learning_rate: float = 0.01, optimizer: str = 'adam'):
        self.layers = layers
        self.learning_rate = learning_rate
        self.optimizer = optimizer

    def add_layer(self, layer: Dict):
        self.layers.append(layer)

    def remove_layer(self, layer_index: int):
        if layer_index < len(self.layers):
            del self.layers[layer_index]

    def train(self, inputs: np.ndarray, targets: np.ndarray, epochs: int = 100):
        # Simplified training loop for demonstration purposes
        for epoch in range(epochs):
            # Forward pass
            outputs = inputs
            for layer in self.layers:
                if layer['type'] == 'dense':
                    outputs = np.dot(outputs, layer['weights']) + layer['bias']
                elif layer['type'] == 'relu':
                    outputs = np.maximum(outputs, 0)

            # Backward pass and weight updates omitted for brevity
            print(f'Epoch {epoch+1}, Loss: {np.mean(np.square(outputs - targets))}')