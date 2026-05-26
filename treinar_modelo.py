
import configparser
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Pasta das imagens de referência
IMG_DIR = os.path.join(os.path.dirname(__file__), 'static', 'imagens')

def carregar_imagem(caminho, coordenadas):
    """Carrega imagem em grayscale, recorta ROI e redimensiona"""
    x, y, w, h = coordenadas
    img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
    roi = img[y:y+h, x:x+w]
    roi = cv2.resize(roi, (64,64))
    roi = roi.astype("float32") / 255.0
    return roi.reshape(64,64,1)


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,GlobalAveragePooling2D,
    Dropout, BatchNormalization, Input
)
from tensorflow.keras.callbacks import EarlyStopping

def treinar(camera, programa):
    x, y = [], []
    

    config = configparser.ConfigParser()
    config.read(f'config_{camera}_{programa}.ini')
    n_rois = config.getint('Ferramentas', 'n_rois')
  


    # Listar imagens OK e NOK
    # Templates OK / NOK (mantidos)
    template_images_ok = [f'cam{camera}_ref_programa{programa}_OK_{i if i>0 else ""}.png' for i in range(0, 100)]
    template_images_nok = [f'cam{camera}_ref_programa{programa}_NOK_{i if i>0 else ""}.png' for i in range(0, 100)]


    for i in range(1, n_rois+1):  # Três ROIs
            section_name = f'ROI{i}'
            if section_name in config:
                x_coord = int(config[section_name]['x'])
                if(x_coord == None):
                     x_coord = int(config[section_name]['x_anterior'])

                y_coord = int(config[section_name]['y'])
                if(y_coord == None):
                     y_coord = int(config[section_name]['y_anterior'])

                w_cood = int(config[section_name]['width'])
                if(w_cood == None):
                     w_cood = int(config[section_name]['width_anterior'])
                     
                h_coord = int(config[section_name]['height'])
                if(h_coord == None):
                     h_coord = int(config[section_name]['height_anterior'])
            coordenadas = (x_coord,y_coord,w_cood,h_coord)

            # 🔹 Reinicializar as listas a cada ROI
            x, y = [], []
            # Carregar imagens
            for fname in template_images_ok:
                caminho = os.path.join(IMG_DIR, fname)
                if os.path.exists(caminho):
                    x.append(carregar_imagem(caminho, coordenadas))
                    y.append(1)

            for fname in template_images_nok:
                caminho = os.path.join(IMG_DIR, fname)
                if os.path.exists(caminho):
                    x.append(carregar_imagem(caminho, coordenadas))
                    y.append(0)

            x = np.array(x)
            y = np.array(y)

            # Data augmentation
            datagen = ImageDataGenerator(
                rotation_range=10,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1
            )

            model = Sequential([
            Input(shape=(64,64,1)),

            Conv2D(32, (3,3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2,2),

            Conv2D(64, (3,3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2,2),

            Conv2D(128, (3,3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2,2),

            Conv2D(256, (3,3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2,2),

            GlobalAveragePooling2D(), 

            Dense(128, activation='relu'),
            Dropout(0.5),

            Dense(1, activation='sigmoid')
        ])


            model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
            
            

            # Treinar com data augmentation
            model.fit(datagen.flow(x, y, batch_size=16), epochs=70)

            # Salvar modelo
            modelo_path = f"modelo_cam{camera}_prog{programa}.keras"
            model.save(modelo_path)
            print(f"Modelo salvo em '{modelo_path}'")

    return model.summary()

def testar_modelo(model, frame, coordenadas):
    """Testa modelo em um frame capturado"""
    img = carregar_imagem(frame, coordenadas).reshape(1,28,28,1)
    pred = model.predict(img)
    resultado = 1 if pred[0][0] >= 0.5 else 0
    return resultado


   