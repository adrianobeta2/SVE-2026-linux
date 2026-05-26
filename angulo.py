import cv2
import numpy as np

def gamma_res(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

def configurar_camera(img, brightness=0, contrast=1.0, exposure=1.0):
    img_adjusted = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)
    img_adjusted = cv2.convertScaleAbs(img_adjusted, alpha=1, beta=exposure * 100)
    return img_adjusted

def analiseAngulo(
    camera,
    programa,
    imagem,
    coordenadas,
    angulo_tolerancia=5,
    contrast=1.0,
    brightness=0,
    gamma=1.0,
    exposure=1.0
):
    """
    Analisa o ângulo médio de linhas detectadas em uma ROI de uma imagem.

    Parâmetros:
        roi         : tuple (x, y, width, height) — região de interesse
        camera      : identificador da câmera (para logging/contexto)
        programa    : identificador do programa (para logging/contexto)
        imagem      : caminho da imagem (str) ou array numpy (já carregado)
        coordenadas : tuple (x_initial, y_initial) — origem da ROI na imagem
        angulo_tolerancia : tolerância em graus para filtrar linhas (default=5)
        contrast    : fator de contraste (default=1.0)
        brightness  : valor de brilho (default=0)
        gamma       : correção de gamma (default=1.0)
        exposure    : fator de exposição (default=1.0)

    Retorno:
        float: ângulo médio detectado em graus, ou None se nenhuma linha for encontrada.
    """

    # Carregar imagem
    if isinstance(imagem, str):
        img = cv2.imread(imagem, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Imagem não encontrada: {imagem}")
    elif isinstance(imagem, np.ndarray):
        img = imagem if len(imagem.shape) == 2 else cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    else:
        raise TypeError("'imagem' deve ser um caminho (str) ou numpy array.")

    # Extrair coordenadas e dimensões da ROI
    roi = coordenadas
    x_roi, y_roi, width, height = roi

    # Pré-processamento
    img_adjusted = configurar_camera(img, brightness=brightness, contrast=contrast, exposure=exposure)
    img_processed = gamma_res(img_adjusted, gamma=gamma)

    # Recorte da ROI
    roi_crop = img_processed[y_roi:y_roi + height, x_roi:x_roi + width]

    if roi_crop.size == 0:
        raise ValueError("ROI vazia — verifique as coordenadas e dimensões informadas.")

    # Processamento da ROI
    roi_equalized = cv2.equalizeHist(roi_crop)
    roi_blurred = cv2.GaussianBlur(roi_equalized, (3, 3), 0)
    edges = cv2.Canny(roi_blurred, threshold1=20, threshold2=40)

    # Detecção de linhas
    linesP = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=10,
        minLineLength=3,
        maxLineGap=2
    )

    if linesP is None:
        print(f"[Camera={camera} | Programa={programa}] Nenhuma linha detectada.")
        return None

    # Cálculo dos ângulos com filtragem por tolerância
    angles = []
    for line in linesP:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append(angle)

    if not angles:
        print(f"[Camera={camera} | Programa={programa}] Nenhuma linha após filtragem.")
        return None

    mean_angle = np.mean(angles)

    # Filtragem por tolerância em relação ao ângulo médio
    filtered_angles = [a for a in angles if abs(a - mean_angle) <= angulo_tolerancia]

    if filtered_angles:
        mean_angle = np.mean(filtered_angles)

    print(f"[Camera={camera} | Programa={programa}] Ângulo médio: {mean_angle:.2f}° | Linhas: {len(linesP)}")
    return mean_angle