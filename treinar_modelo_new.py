import configparser
import os
from PIL import Image

import cv2
import numpy as np
from onnx import load_model
from onnx import load_model
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator



import random
from pathlib import Path

from servidor import MODELOS

# Pasta das imagens de referência
IMG_DIR = os.path.join(os.path.dirname(__file__), 'static', 'imagens')

IMG_SIZE = 224




# ===== CONFIG =====
IMAGES_OK = "imagens_ok"
IMAGES_NOK = "imagens_nok"
DATASET_DIR = "dataset"



# =========================================================
# Carregar imagem + ROI (AGORA EM RGB 224x224)
# =========================================================
def carregar_imagem(caminho, coordenadas):
    x, y, w, h = coordenadas
    img = cv2.imread(caminho)

    if img is None:
        return None

    roi = img[y:y+h, x:x+w]

    if roi.size == 0:
        return None

    roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    roi = roi.astype("float32") / 255.0
    return roi


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,GlobalAveragePooling2D,
    Dropout, BatchNormalization, Input
)
from tensorflow.keras.callbacks import EarlyStopping

from tensorflow.keras.callbacks import Callback , Callback

class ProgressoTreino(Callback):
    def __init__(self, total_epochs):
        super().__init__()
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        epoch_atual = epoch + 1

        write_status({
            "running": True,
            "epoch": epoch_atual,
            "total_epochs": self.total_epochs,
            "progress": int((epoch_atual / self.total_epochs) * 100),
            "mensagem": f"Epoch {epoch_atual}/{self.total_epochs}"
        })

        print(f"[CALLBACK] Epoch {epoch_atual}/{self.total_epochs}")

def treinar_keras(camera, programa):
    x, y = [], []
    

    config = configparser.ConfigParser()
    config.read(f'config_{camera}_{programa}.ini')
    n_rois = config.getint('Ferramentas', 'n_rois')
  


    # Listar imagens OK e NOK
    # Templates OK / NOK (mantidos)
    template_images_ok = [f'cam{camera}_ref_programa{programa}_OK_{i if i>0 else ""}.png' for i in range(0, 200)]
    template_images_nok = [f'cam{camera}_ref_programa{programa}_NOK_{i if i>0 else ""}.png' for i in range(0, 200)]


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
            
            total_epochs = 70

            # Treinar com data augmentation
            #callback_progresso = ProgressoTreino(total_epochs)
            model.fit(datagen.flow(x, y, batch_size=16), epochs=total_epochs) #, callbacks=[callback_progresso])
           

            # Salvar modelo
            modelo_path = f"modelo_cam{camera}_prog{programa}.keras"
            model.save(modelo_path)
            print(f"Modelo salvo em '{modelo_path}'")

    return model.summary()

    
MODELOS_KERAS = {}
def carregar_modelo_keras(camera, programa):
    chave = f"{camera}_{programa}"
    if chave not in MODELOS_KERAS:
        caminho = f"modelo_cam{camera}_prog{programa}.keras"
        # Verificar se o arquivo existe antes de carregar
        if not os.path.exists(caminho):
            raise FileNotFoundError(f"Modelo não encontrado: {os.path.abspath(caminho)}")
        
        from tensorflow.keras.models import load_model

        
        MODELOS_KERAS[chave] = load_model(caminho,compile=False)
        print(f"✅ Modelo {chave} carregado na GPU.")
    return MODELOS_KERAS[chave]

CLASS_MAP = {
    0: "OK",
    1: "NOK"
}
def predizer_keras(model,frame, coordenadas, threshold=0.7):
    """
    Predição OK / NOK usando TensorFlow + Transfer Learning

    :param camera: id da câmera
    :param programa: id do programa
    :param roi: índice da ROI
    :param frame: frame OpenCV (BGR)
    :param coordenadas: (x, y, w, h)
    :param threshold: limiar de decisão
    :return: True = OK | False = NOK
    """
   
    # Carrega modelo treinado
    #model = carregar_modelo_keras(camera, programa, roi)

    x, y, w, h = coordenadas

    # --- Recorte da ROI ---
    roi_img = frame[y:y+h, x:x+w]

    if roi_img.size == 0:
        return False  # fail-safe

    roi_img = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY) 
    roi_img = cv2.resize(roi_img, (64, 64))

    roi_img = roi_img.astype("float32") 

    # adiciona dimensão do canal
    roi_img = np.expand_dims(roi_img, axis=-1)  # (64,64) → (64,64,1)



    # Batch dimension
    roi_img = np.expand_dims(roi_img, axis=0)

    # --- Predição ---
    prob_ok = float(model.predict(roi_img, verbose=0)[0][0])
    
    
    print(f"class: {prob_ok}")
    # --- Decisão ---
    return prob_ok < threshold

### ################ criar dataset no formato YOLO (imagens + labels) para cada câmera/programa/ROI alem do modelo ################

#DATASET_DIR = f"dataset/yamls"  # pasta base do dataset

TRAIN_SPLIT = 0.8



# DENFINICAO DE CLASSES
CLASSES = {
    "ok": 0,
    "nok": 1
}


def get_dataset_dir(camera, programa):
    return Path("dataset", f"cam{camera}_prog{programa}")


def arquivo_dataset(camera, programa):
    dataset_dir = get_dataset_dir(camera, programa)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    yaml = f"""path: {dataset_dir.resolve()}
train: images/train
val: images/val

names:
  0: ok
  1: nok
"""

    with open(dataset_dir / "data.yaml", "w") as f:
        f.write(yaml)

    print("✅ data.yaml criado")


def yolo_label(x, y, w, h, iw, ih, class_id):
    xc = (x + w / 2) / iw
    yc = (y + h / 2) / ih
    return f"{class_id} {xc:.6f} {yc:.6f} {w/iw:.6f} {h/ih:.6f}"




def gerar_dataset_yolo(camera, programa):

    config = configparser.ConfigParser()
    config.read(f'config_{camera}_{programa}.ini')

    n_rois = config.getint('Ferramentas', 'n_rois')

    template_ok = [
        f'cam{camera}_ref_programa{programa}_OK_{i if i > 0 else ""}.png'
        for i in range(0, 100)
    ]

    template_nok = [
        f'cam{camera}_ref_programa{programa}_NOK_{i if i > 0 else ""}.png'
        for i in range(0, 100)
    ]

    amostras = []

    dataset_dir = get_dataset_dir(camera, programa)

    for p in [
        "images/train", "images/val",
        "labels/train", "labels/val"
    ]:
        (dataset_dir / p).mkdir(parents=True, exist_ok=True)

    for i in range(1, n_rois + 1):
        sec = f'ROI{i}'
        if sec not in config:
            continue

        x = int(config[sec].get('x', config[sec].get('x_anterior')))
        y = int(config[sec].get('y', config[sec].get('y_anterior')))
        w = int(config[sec].get('width', config[sec].get('width_anterior')))
        h = int(config[sec].get('height', config[sec].get('height_anterior')))

        roi = (x, y, w, h)

        for fname in template_ok:
            caminho = os.path.join(IMG_DIR, fname)
            if os.path.exists(caminho):
                amostras.append((caminho, roi, CLASSES["ok"]))
                print(
                f"[INFO] Cam={camera} Prog={programa} "
                f"ROI={i} Classe=OK Img={fname}"
            )

        for fname in template_nok:
            caminho = os.path.join(IMG_DIR, fname)
            if os.path.exists(caminho):
                amostras.append((caminho, roi, CLASSES["nok"]))
                print(
                f"[INFO] Cam={camera} Prog={programa} "
                f"ROI={i} Classe=NOK Img={fname}"
            )

    random.shuffle(amostras)
    split = int(len(amostras) * TRAIN_SPLIT)

    for idx, (img_path, roi, class_id) in enumerate(amostras):

        subset = "train" if idx < split else "val"

        img = cv2.imread(img_path)
        if img is None:
            continue

        h_img, w_img = img.shape[:2]
        img_name = f"{Path(img_path).stem}_{idx}.jpg"

        out_img = dataset_dir / "images" / subset / img_name
        cv2.imwrite(str(out_img), img)

        x, y, w, h = roi

        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = min(w, w_img - x)
        h = min(h, h_img - y)

        if w <= 0 or h <= 0:
            print(f"[WARN] ROI inválida ignorada | Cam={camera} Prog={programa}")
            continue


        label = yolo_label(x, y, w, h, w_img, h_img, class_id)

        out_lbl = dataset_dir / "labels" / subset / f"{Path(img_name).stem}.txt"
        with open(out_lbl, "w") as f:
            f.write(label + "\n")

        print(f"[CAM{camera} PROG{programa}] {subset} -> {img_name}")

    print("\n✅ Dataset YOLO gerado com sucesso!")



import shutil
from pathlib import Path

def limpar_treino(camera, programa):
    base_treinos = Path("runs/detect/treinos")
    treino_dir = base_treinos / f"cam{camera}_prog{programa}"

    if treino_dir.exists() and treino_dir.is_dir():
        shutil.rmtree(treino_dir)
        print(f"🧹 Treino removido: {treino_dir}")
    else:
        print(f"ℹ️ Treino não existe: {treino_dir}")

import shutil

def limpar_dataset(camera, programa):
    dataset_dir = get_dataset_dir(camera, programa)

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
        print(f"🧹 Pasta removida completamente: {dataset_dir}")
    else:
        print(f"ℹ️ Pasta não existe, nada a remover: {dataset_dir}")




from ultralytics import YOLO
MODEL_BASE = "yolo11n.pt"   # leve e rápido
#DATA_YAML = "dataset/data.yaml"
EPOCHS = 60
IMG_SIZE_YOLO = 512

from training_state import write_status

def on_epoch_end(trainer):
    epoch = trainer.epoch + 1
    total = trainer.args.epochs  # YOLO v8+

    write_status({
        "running": True,
        "epoch": epoch,
        "total_epochs": total,
        "progress": int((epoch / total) * 100),
        "mensagem": f"Epoch {epoch}/{total}"
    })

    print(f"[CALLBACK] Epoch {epoch}/{total}")

def criar_modelo(camera, programa, img_size, modelo_base):
    dataset_dir = get_dataset_dir(camera, programa)
    data_yaml = dataset_dir / "data.yaml"
      
    model = YOLO(modelo_base)
    from training_state import write_status

    write_status({
        "running": True,
        "epoch": 0,
        "total_epochs": EPOCHS,
        "progress": 0,
        "mensagem": "Iniciando treinamento..."
    })
    
    model.add_callback("on_train_epoch_end", on_epoch_end)
    model.train(
        data=data_yaml,
        
        epochs=EPOCHS,
        imgsz=img_size,
        project="treinos",
        batch=16,
        device=0,
        name=f"cam{camera}_prog{programa}",
    )
    write_status({
        "running": False,
        "epoch": EPOCHS,
        "total_epochs": EPOCHS,
        "progress": 100,
        "mensagem": "Treinamento concluído"
    })
    print("\n🎯 Treinamento finalizado!")



def gerar_modelo(camera, programa, img_size, modelo_base):
    limpar_dataset(camera, programa)
    limpar_treino(camera, programa)   
    arquivo_dataset(camera, programa)
    gerar_dataset_yolo(camera, programa)
    criar_modelo(camera, programa, img_size, modelo_base)

### rede resnet18 ou mobilenetv2 (mais leve) para comparar com o yolo (que é mais complexo mas pode ser mais preciso e rápido na inferência)


def gerar_dataset_resnet(camera, programa):

    config = configparser.ConfigParser()
    config.read(f'config_{camera}_{programa}.ini')

    n_rois = config.getint('Ferramentas', 'n_rois')

    dataset_dir = get_dataset_dir(camera, programa)

    for subset in ["train", "val"]:
        for classe in ["ok", "nok"]:
            (dataset_dir / subset / classe).mkdir(parents=True, exist_ok=True)

    amostras = []

    for i in range(1, n_rois + 1):
        sec = f'ROI{i}'
        if sec not in config:
            continue

        x = int(config[sec].get('x'))
        y = int(config[sec].get('y'))
        w = int(config[sec].get('width'))
        h = int(config[sec].get('height'))

        roi = (x, y, w, h)

        for classe in ["OK", "NOK"]:
            for idx in range(0, 100):
                nome = f'cam{camera}_ref_programa{programa}_{classe}_{idx if idx > 0 else ""}.png'
                caminho = os.path.join(IMG_DIR, nome)

                if os.path.exists(caminho):
                    amostras.append((caminho, roi, classe.lower()))

    random.shuffle(amostras)
    split = int(len(amostras) * TRAIN_SPLIT)

    for idx, (img_path, roi, classe) in enumerate(amostras):

        subset = "train" if idx < split else "val"

        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x, y, w, h = roi
        crop = img[y:y+h, x:x+w]

        if crop.size == 0:
            continue

        img_name = f"{Path(img_path).stem}_{idx}.jpg"
        out_path = dataset_dir / subset / classe / img_name

        Image.fromarray(crop).save(out_path)

    print("✅ Dataset ResNet gerado!")
   

EPOCHS_RESNET =20

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def treinar_resnet(camera, programa, img_size):

    dataset_dir = get_dataset_dir(camera, programa)

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
       )
    ])


    train_dataset = datasets.ImageFolder(dataset_dir / "train", transform=transform)
    val_dataset = datasets.ImageFolder(dataset_dir / "val", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    model = models.resnet34(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    write_status({
        "running": True,
        "epoch": 0,
        "total_epochs": EPOCHS_RESNET,
        "progress": 0,
        "mensagem": "Iniciando treinamento ResNet..."
    })
    for epoch in range(20):
        model.train()
        total_loss = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")
        progress = int(((epoch + 1) / EPOCHS_RESNET) * 100)

        write_status({
            "running": True,
            "epoch": epoch + 1,
            "total_epochs": EPOCHS_RESNET,
            "progress": progress,
            "mensagem": f"Epoch {epoch + 1}/{EPOCHS_RESNET} | Loss: {total_loss:.4f}"
        })
    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
   
    from sklearn.metrics import classification_report
    # Avaliação final  
    labels_real, preds = avaliar_modelo(model, val_loader, device)
    from sklearn.metrics import confusion_matrix
    print("\n📊 Relatório detalhado:")
    print(classification_report(labels_real, preds, target_names=["nok", "ok"]))

    cm = confusion_matrix(labels_real, preds)
    print(cm)
    torch.save(model.state_dict(), dataset_dir / "modelo_resnet34.pth")
    print(train_dataset.class_to_idx)
    write_status({
        "running": False,
        "epoch": EPOCHS_RESNET,
        "total_epochs": EPOCHS_RESNET,
        "progress": 100,
        "mensagem": "Treinamento ResNet concluído"
    })
    print("🎯 Modelo ResNet treinado!")
  

def gerar_modelo_resnet(camera, programa, img_size):
    limpar_dataset(camera, programa)
    gerar_dataset_resnet(camera, programa)
    treinar_resnet(camera, programa, img_size)

from sklearn.metrics import accuracy_score

def avaliar_modelo(model, val_loader, device):

    model.eval()
    preds = []
    labels_real = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)

            preds.extend(predicted.cpu().numpy())
            labels_real.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_real, preds)
    

    print(f"\n🎯 Accuracy validação: {acc * 100:.2f}%")

    return labels_real, preds



### INFERÊNCIA COM O MODELO RESNET TREINADO (CLASSIFICAÇÃO DE ROIs) ###
def carregar_modelo(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location= device))
    
    model.to(device) 
    model.eval()

    return model, device

TRANSFORM_INFER = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def classificar_roi(model, device, frame, roi):

    x, y, w, h = roi
    crop = frame[y:y+h, x:x+w]

    print("Shape crop:", crop.shape)
    print("Tipo:", crop.dtype)

    if crop.size == 0:
        return False

    # debug imagem original
    cv2.imwrite("teste_bgr.jpg", crop)

    # converter para RGB (modelo foi treinado em RGB)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    # converter para PIL
    img_pil = Image.fromarray(crop)

    # debug RGB correto
    img_pil.save("teste_rgb.jpg")

    # aplicar transform igual ao treino
    img = TRANSFORM_INFER(img_pil).unsqueeze(0).to(device)

    # debug device
    print("Model device:", next(model.parameters()).device)
    print("Image device:", img.device)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    conf_val = conf.item()
    pred_val = pred.item()

    print("Pred:", pred_val, "Conf:", conf_val)

    # threshold de segurança
    if conf_val < 0.70:
        return False

    # classes do ImageFolder
    # 0 = nok
    # 1 = ok
    return pred_val == 1



    ################# mobilenetv2 (mais leve que a resnet18, pode ser mais rápido na inferência mas talvez menos preciso) #################


def gerar_dataset_mobilenetv2(camera, programa):

    config = configparser.ConfigParser()
    config.read(f'config_{camera}_{programa}.ini')

    n_rois = config.getint('Ferramentas', 'n_rois')

    dataset_dir = get_dataset_dir(camera, programa)

    for subset in ["train", "val"]:
        for classe in ["ok", "nok"]:
            (dataset_dir / subset / classe).mkdir(parents=True, exist_ok=True)

    amostras = []

    for i in range(1, n_rois + 1):
        sec = f'ROI{i}'
        if sec not in config:
            continue

        x = int(config[sec].get('x'))
        y = int(config[sec].get('y'))
        w = int(config[sec].get('width'))
        h = int(config[sec].get('height'))

        roi = (x, y, w, h)

        for classe in ["OK", "NOK"]:
            for idx in range(0, 100):
                nome = f'cam{camera}_ref_programa{programa}_{classe}_{idx if idx > 0 else ""}.png'
                caminho = os.path.join(IMG_DIR, nome)

                if os.path.exists(caminho):
                    amostras.append((caminho, roi, classe.lower()))

    random.shuffle(amostras)
    split = int(len(amostras) * TRAIN_SPLIT)

    for idx, (img_path, roi, classe) in enumerate(amostras):

        subset = "train" if idx < split else "val"

        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x, y, w, h = roi
        crop = img[y:y+h, x:x+w]

        if crop.size == 0:
            continue

        img_name = f"{Path(img_path).stem}_{idx}.jpg"
        out_path = dataset_dir / subset / classe / img_name

        Image.fromarray(crop).save(out_path)

    print("✅ Dataset MobileNetV2 gerado!")


from torchvision.models import mobilenet_v2

def treinar_mobilenet(camera, programa):

    dataset_dir = get_dataset_dir(camera, programa)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = datasets.ImageFolder(dataset_dir / "train", transform=transform)
    val_dataset   = datasets.ImageFolder(dataset_dir / "val",   transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=16)

    # 🔥 MobileNetV2
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(20):
        model.train()
        total_loss = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

    # salvar classes (evita inversão)
    torch.save(train_dataset.classes, dataset_dir / "classes.pth")

    # avaliação
    labels_real, preds = avaliar_modelo(model, val_loader, device)
    

    torch.save(model.state_dict(), dataset_dir / "modelo_mobilenetv2.pth")
    print("🎯 Modelo MobileNetV2 treinado!")


def gerar_modelo_mobilenet(camera, programa):
    limpar_dataset(camera, programa)
    gerar_dataset_mobilenetv2(camera, programa)
    treinar_mobilenet(camera, programa)

#################inferência com o modelo mobilenetv2 treinado #################

from torchvision.models import mobilenet_v2

def carregar_modelo_mobilenet(model_path):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 2)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    #class_names = torch.load(classes_path)

    return model, device


def classificar_roi_mobilenetv2(model, device, frame, roi):

    x, y, w, h = roi
    crop = frame[y:y+h, x:x+w]

    if crop.size == 0:
        return False

 
    cv2.imwrite("teste_nok.jpg", crop)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    img = transform(crop).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probs  = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    if conf.item() < 0.80: 
      return False  # tratar como NOK por segurança
    

    classe = "nok" if pred.item() == 0 else "ok"

    print("Classe:", classe, "Conf:", conf.item())

    if classe == "ok":
        status_rna = True
    elif classe == "nok":
        status_rna = False
    else:
        status_rna = True

    return status_rna
