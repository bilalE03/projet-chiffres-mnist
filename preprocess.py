import numpy as np
import cv2

def process_canvas_image(image_data):
    # 1. Lecture de l'image
    img = np.array(image_data)

    # 2. Gestion Couleurs
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    
    # Inversion (Papier blanc -> Fond noir pour l'IA)
    img = cv2.bitwise_not(img)
    
    # 3. Recadrage (Bounding Box)
    coords = cv2.findNonZero(img)
    if coords is None:
        return np.zeros((1, 784)), img # 784 car 28*28

    x, y, w, h = cv2.boundingRect(coords)
    img_cropped = img[y:y+h, x:x+w]

    # 4. Redimensionner INTELLIGENT (vers 20x20 d'abord pour garder des marges)
    # MNIST est en 28x28, mais le chiffre touche rarement les bords.
    # On met le chiffre dans 20x20, puis on le centre dans 28x28.
    if max(w, h) > 0:
        scale = 20.0 / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img_resized = cv2.resize(img_cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        img_resized = img_cropped

    # 5. Centrer dans 28x28 (Format MNIST)
    img_final_28x28 = np.zeros((28, 28), dtype=np.uint8)
    pad_x = (28 - img_resized.shape[1]) // 2
    pad_y = (28 - img_resized.shape[0]) // 2
    img_final_28x28[pad_y:pad_y+img_resized.shape[0], pad_x:pad_x+img_resized.shape[1]] = img_resized

    # 6. Epaissir le trait (Dilation légère)
    kernel = np.ones((2, 2), np.uint8) 
    img_final_28x28 = cv2.dilate(img_final_28x28, kernel, iterations=1)

    # 7. Normalisation & Aplatissement
    img_normalized = img_final_28x28 / 255.0
    
    # MNIST n'a PAS besoin de Transpose (.T), il est droit !
    X_input = img_normalized.reshape(1, 784)

    return X_input, img_final_28x28