import numpy as np

class NeuralNetwork:
    def __init__(self, weights_path='model_weights.npz'):
        data = np.load(weights_path)
        self.W1 = data['W1']
        self.b1 = data['b1']
        self.W2 = data['W2']
        self.b2 = data['b2']

    def relu(self, z):
        # La fonction ReLU (plus performante que Sigmoid pour MNIST)
        return np.maximum(0, z)

    def softmax(self, z):
        # Pour transformer les résultats en probabilités (0 à 1)
        exp_z = np.exp(z - np.max(z)) # Astuce pour éviter l'overflow
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def predict(self, X):
        # X doit être de forme (1, 784)
        
        # Couche cachée (Input -> Hidden)
        z2 = np.dot(X, self.W1) + self.b1
        a2 = self.relu(z2) # On utilise ReLU ici

        # Couche de sortie (Hidden -> Output)
        z3 = np.dot(a2, self.W2) + self.b2
        
        # Probabilités finales
        probs = self.softmax(z3)
        
        return np.argmax(probs), np.max(probs)