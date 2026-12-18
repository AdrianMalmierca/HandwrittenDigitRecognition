import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk

from PIL import Image, ImageDraw
from tensorflow.keras.datasets import mnist
from tkinter import simpledialog

#Save file
fichier_modele = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "modele.npz"
)

def sauvegarder_modele():
    np.savez(fichier_modele, W1=W1, W2=W2, b1=b1, b2=b2, loss_history=loss_history, accuracy_history=accuracy_history)

#recover data
def charger_modele():
    global W1, W2, b1, b2, loss_history, accuracy_history

    with np.load(fichier_modele) as data:
        W1 = data["W1"]
        W2 = data["W2"]
        b1 = data["b1"]
        b2 = data["b2"]
        loss_history = data["loss_history"].tolist()

        if "accuracy_history" in data.files:
            accuracy_history = data["accuracy_history"].tolist()
        else:
            accuracy_history = []

n_entrees = 1024
n_cachees = 64
n_sorties = 10

np.random.seed(42) #the random numbers are always the same to has always the same results during the trainning

W1 = np.random.randn(n_entrees, n_cachees) * 0.1 #has the 10240 weights between the entrance and the hidden layer
b1 = np.zeros(n_cachees) #biases 0

W2 = np.random.randn(n_cachees, n_sorties) * 0.1 #has the 100 weights between the hidden layer and the exit
b2 = np.zeros(n_sorties)

"""
Inside W1:
        Neurone 1	Neurone 2	...	Neurone 10
Píxel 1	W1[0][0]	W1[0][1]	...	W1[0][9]
Píxel 2	W1[1][0]	W1[1][1]	...	W1[1][9]
...	...	...	...	...
Píxel 1024	W1[1023][0]	W1[1023][1]	...	W1[1023][9]
"""

"""
x_train: images for training
t_train: number of the image
x_test: images for test
t_test:	number of the image
"""
(x_train, t_train), (x_test, t_test) = mnist.load_data()

#Make bigger the images, because the images are 28x28 and we want 32x32
"""
- (0, 0): no new images
- (2, 2): 2 pixels up and down
- (2, 2): 2 pixels left and right
"""
x_train = np.pad(x_train, ((0, 0), (2, 2), (2, 2)))
x_test = np.pad(x_test, ((0, 0), (2, 2), (2, 2)))

#Transform and normalize
#reshape transform the image into a vector of 1024 pixels and divided by 255 to transform values into 0 and 1
donnees = x_train.reshape(-1, 1024) / 255.0
donnees_test = x_test.reshape(-1, 1024) / 255.0

#Generete the expected values
target = np.eye(10)[t_train] #transform the number into one-hot: 0 = 1000000000, 1 = 0100000000
target_test = np.eye(10)[t_test]

#Peronal data for training, to save the drawings in the same directory
fichier = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chiffres_personnels.npz")

images_personnelles = np.empty((0, 1024)) #matrix to save the images of 1024 pixels (drawing of the person)
labels_personnels = np.array([], dtype=int) #a vector to save the number

if os.path.exists(fichier): #to verify if already exists saved drawings, if they exist, it recovers them
    with np.load(fichier) as data:
        images_personnelles = data["images"]
        labels_personnels = data["labels"]

    #Add the personal images to MNIST
    donnees = np.vstack(( #to add the rows under MNIST images
        donnees,
        np.repeat(images_personnelles, 20, axis=0) #axis=0 to repeat the full rows and repeat 20 times
    ))

    #the same than with données to keep the correspondency between images and numbers
    target = np.vstack((
        target,
        np.eye(10)[np.repeat(labels_personnels, 20)]
    ))

    print("Images personnelles :", len(images_personnelles))

def z(a, W, b):
    return a @ W + b #equal to: w1 * a1 + w2 * a2 + b

#Activation function
def h(s):
    return 1 / (1 + np.exp(-s))

def dh(s):
    return h(s) * (1 - h(s))

#Propagation
def f(x):
    z1 = z(x, W1, b1)
    h1 = h(z1)

    z2 = z(h1, W2, b2)
    y = h(z2)

    return z1, h1, y

#Loss function
"""
def L():
    loss = 0
    _, _, predictions = f(donnees) #devueve 10 predicciones por imagen

    for i in range(len(donnees)):#recorre las 10 imágenes
        for j in range(10): #recorre las 10 predicciones de cada imagen
            y = predictions[i][j]
            d = target[i][j]
            #predictions[3]: Las 10 predicciones de la imagen del 3
            #predictions[3][7]: Predicción de que la imagen del 3 sea un 7
            #target[3][7]: Valor esperado: 0

            y = np.clip(y, 1e-10, 1 - 1e-10)#establece un valor mínimo de 0.0000000001 y máximo de 0.9999999999
            #para evitar que las predicciones sean exactamente 0 o 1.
            #Si por ejemplo el valor esperado es 1 y la predicción también es , la pérdida es
            # 0 por continuidad, pero Python no puede calcular directamente log(0) y devuelve un error

            loss += -(d * log(y) + (1 - d) * log(1 - y))

    return loss
"""
#the same but more efficient because it needs to do a lot of operations
def L():
    _, _, y = f(donnees)

    y = np.clip(y, 1e-10, 1 - 1e-10) #to dont calculate log(0)

    loss = -np.sum(
        target * np.log(y) +
        (1 - target) * np.log(1 - y)
    ) #calculate the sum of all the exist neurones of all the images

    return loss

#Predictions
def afficher_predictions():
    for i in range(10):
        _, _, y = f(donnees[i])

        prediction = np.argmax(y)
        erreur = np.sum(np.abs(y - target[i])) #sum the absolut differences between the 10 predictions
        #of one image and the 10 expected values

        print("Cible :", t_train[i],
              "Prédiction :", prediction,
              "Erreur :", round(erreur, 4))


print("Prédictions initiales :")
afficher_predictions()

print("Perte initiale :", L())

#Training
lr = 0.01
batch_size = 32
loss_history = []
accuracy_history = []

if os.path.exists(fichier_modele):

    charger_modele()
    print("Modèle chargé avec succès")

else:

    for epoch in range(40):

        indices = np.random.permutation(len(donnees)) #generate the index of the images

        for i in range(0, len(donnees), batch_size):
            batch = indices[i:i + batch_size] #select group of 32 index to train at the same time

            x = donnees[batch] #recover the images selected
            d = target[batch] #and the index

            #Propagation
            z1, h1, y = f(x)

            #Delta calculate
            delta2 = y - d #calculate the difference between the predictions and the neurones exit values

            delta1 = (delta2 @ W2.T) * dh(z1) #the hidden neurones dont have an own result, that's why we need to calculate its contribution
            #to the error using exist deltas, the weights and the derivative of the sigmoid
            #equal to: (y - d) * w31 * dh(z1) but at the same time now

            #Gradientes de la capa escondida
            dW1 = x.T @ delta1 #sum the pixels and the hiden deltas
            db1 = np.sum(delta1, axis=0) #sum the hidden deltas for each neurone

            #Gradientes de la capa de salida
            dW2 = h1.T @ delta2 #the same but with exit deltas
            db2 = np.sum(delta2, axis=0)

            #Actualización de pesos y biais
            W1 -= lr * dW1
            b1 -= lr * db1

            W2 -= lr * dW2
            b2 -= lr * db2

        loss_history.append(L())

        #Calculate accuracy on test data
        _, _, y_test = f(donnees_test)

        predictions = np.argmax(y_test, axis=1)

        precision = np.mean(predictions == t_test) * 100

        accuracy_history.append(precision)

        print("Epoch :", epoch + 1,
              "Perte :", loss_history[-1])

    sauvegarder_modele()


_, _, y = f(donnees_test)

predictions = np.argmax(y, axis=1) #gets the highest activation position
#but we only need the highest between the 10 predictions of the images, so we search horizontally

precision = np.mean(predictions == t_test) * 100 #compare the real numbers with the predictions

print("Précision :", round(precision, 2), "%")

print("\nPrédictions finales :")
afficher_predictions()

print("Perte finale :", L())

#Loss function evolution
plt.plot(loss_history)
plt.xlabel("Itérations")
plt.ylabel("Perte (L)")
plt.title("Évolution de la fonction de perte")
plt.grid(True)
plt.show()

#Accuracy evolution
plt.plot(range(1, len(accuracy_history) + 1), accuracy_history)

plt.xlabel("Époques")
plt.ylabel("Précision (%)")
plt.title("Évolution de la précision du modèle")

plt.ylim(0, 100)
plt.grid(True)
plt.show()

#Show the images and the predictions
fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for i in range(10):

    _, _, y = f(donnees_test[i])
    prediction = np.argmax(y)

    #- i // 5: row.
    #- i % 5: column
    axes[i // 5, i % 5].imshow(
        donnees_test[i].reshape(32, 32), #redo the image
        cmap="gray_r" #black number and white background
    )
    """
    - donnees[i]: obtiene el vector de 1024 píxeles de la imagen.
    - .reshape(32, 32): convierte el vector en una matriz de 32 × 32.
    - cmap="gray_r": utiliza la escala de grises invertida, para mostrar el número negro y el fondo blanco.
    - imshow(): muestra la imagen.
    """

    axes[i // 5, i % 5].set_title(
        f"Cible : {t_test[i]}\nPrédiction : {prediction}"
    ) #put on the of each image the number

    axes[i // 5, i % 5].axis("off") #hide axes and coords to only show the image

plt.tight_layout()
plt.show()

#Interface
window = tk.Tk()
window.title("Reconnaissance de chiffres")
taille = 320

canvas = tk.Canvas(window, width=taille, height=taille, bg="white")
canvas.pack()

image = Image.new("L", (taille, taille), 255)
draw = ImageDraw.Draw(image)

resultat = tk.Label(window, text="Dessinez un chiffre", font=("Arial", 20))
resultat.pack()

#To draw
def dessiner(event):
    x = event.x #mouse coords
    y = event.y
    r = 15 #pen radius

    canvas.create_oval(x-r, y-r, x+r, y+r, fill="black", outline="black")
    #create_oval() needs the cord of both opposite corners of the rectangle
    #x and y are the mouse positions, so the sum and the rest is to center the circle in that position
    draw.ellipse((x-r, y-r, x+r, y+r), fill=0)

def preparer_image():
    pixels = 255 - np.array(image) #invert the colours to adapt to MNIST
    chiffre = Image.fromarray(pixels) #transform the matrix into a Pillow image

    coords = chiffre.getbbox() #finds the rectangle that has the number

    if coords is None:
        return None

    chiffre = chiffre.crop(coords) #delete the extra margins

    chiffre.thumbnail((20, 20), Image.Resampling.LANCZOS) #reduce the number but keeps the proportions
    #good quality redimension method

    image32 = Image.new("L", (32, 32), 0) #creates an image 32x32

    #Rest the number size and the image size and divided by 2 to distribute the extra space in both sides
    x = (32 - chiffre.width) // 2
    y = (32 - chiffre.height) // 2

    image32.paste(chiffre, (x, y)) #put the number into the center

    pixels = np.array(image32).flatten() / 255.0 #generete 1024 entrance standardized

    return pixels

def reconnaitre():
    pixels = preparer_image()

    if pixels is None:
        resultat.config(text="Dessinez un chiffre")
        return

    _, _, y = f(pixels)
    prediction = np.argmax(y)

    resultat.config(text=f"Prédiction : {prediction}")

    print("Sorties :", np.round(y, 4))

def apprendre():
    #to modify the original variables
    global images_personnelles, labels_personnels
    global W1, W2, b1, b2

    pixels = preparer_image()

    if pixels is None:
        resultat.config(text="Dessinez un chiffre")
        return

    #Ask which is the correct number
    nombre = simpledialog.askinteger(
        "Apprentissage",
        "Quel est le chiffre dessiné ?",
        minvalue=0,
        maxvalue=9,
        parent=window
    )

    if nombre is None:
        return

    #Save the image and the number
    images_personnelles = np.vstack((
        images_personnelles, pixels
    ))

    labels_personnels = np.append(
        labels_personnels, nombre
    )

    #Save data to a file
    np.savez(
        fichier,
        images=images_personnelles,
        labels=labels_personnels
    )

    #Automatically learning
    lr_personnel = 0.002

    for i in range(40):

        #Select 28 images from MNIST
        indices = np.random.choice(len(t_train), 28)

        #Select 3 personal drawings
        indices_personnels = np.random.choice(
            len(images_personnelles), 3
        )

        #Combine MNIST, personal drawings and the actual drawing
        x = np.vstack((
            donnees[indices],
            images_personnelles[indices_personnels],
            pixels
        ))

        d = np.vstack((
            target[indices],
            np.eye(10)[labels_personnels[indices_personnels]],
            np.eye(10)[nombre]
        ))

        #Propagation
        z1, h1, y = f(x)

        #Deltas
        delta2 = y - d
        delta1 = (delta2 @ W2.T) * dh(z1)

        #Gradients
        dW1 = x.T @ delta1
        db1 = np.sum(delta1, axis=0)

        dW2 = h1.T @ delta2
        db2 = np.sum(delta2, axis=0)

        #Weight and biaises update
        W1 -= lr_personnel * dW1
        b1 -= lr_personnel * db1

        W2 -= lr_personnel * dW2
        b2 -= lr_personnel * db2

    #Verify the new prediction
    _, _, y = f(pixels)
    prediction = np.argmax(y)

    resultat.config(
        text=f"Apprentissage terminé : {prediction}"
    )

    print("Cible :", nombre)
    print("Nouvelle prédiction :", prediction)

def effacer():
    canvas.delete("all")
    draw.rectangle((0, 0, taille, taille), fill=255)
    resultat.config(text="Dessinez un chiffre")

#bind to associate a mouse event to a function
canvas.bind("<B1-Motion>", dessiner) #to draw lines
canvas.bind("<Button-1>", dessiner) #to draw points

tk.Button(window, text="Reconnaître", command=reconnaitre).pack() #with pack we put the button inside the window
tk.Button(window, text="Apprendre", command=apprendre).pack()
tk.Button(window, text="Effacer", command=effacer).pack()

window.mainloop()