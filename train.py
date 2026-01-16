import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

def train_mnist():
    print("⏳ Téléchargement de MNIST (ça peut prendre 1 à 2 minutes)...")
    # Téléchargement des 70 000 images (28x28 pixels)
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    
    # Normalisation (0-255 -> 0-1)
    X = X / 255.0
    
    # Conversion des labels en entiers
    y = y.astype(int)

    # Séparation (60k entraînement, 10k test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.14, random_state=42)

    print(f"✅ Données chargées ! Entraînement sur {X_train.shape[0]} images...")

    # Création du modèle (Plus gros que l'ancien car images plus grandes)
    # Hidden Layer : 100 neurones (au lieu de 25)
    clf = MLPClassifier(hidden_layer_sizes=(100,), activation='relu', 
                        solver='adam', max_iter=50, random_state=42, verbose=True)
    
    clf.fit(X_train, y_train)

    print(f"🎯 Précision sur le test : {clf.score(X_test, y_test)*100:.2f}%")

    # Sauvegarde des poids
    # Note : MLPClassifier avec 'relu' a une structure un peu différente
    # mais on va garder la logique simple : Poids + Biais
    np.savez('model_weights.npz', 
             W1=clf.coefs_[0], b1=clf.intercepts_[0], 
             W2=clf.coefs_[1], b2=clf.intercepts_[1])
    
    print("💾 Modèle MNIST sauvegardé sous 'model_weights.npz'")

if __name__ == "__main__":
    train_mnist()