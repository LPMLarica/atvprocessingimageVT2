"""
Processamento de Vídeo com OpenCV
Disciplina: Visão Computacional
Descrição: Script que realiza captura de vídeo, downscaling, extração de ROI,
           aplicação de filtros (Canny, dilatação, erosão) e exibição anotada.
"""

import cv2 as cv
import numpy as np
import sys

# Use 0 para captura pela webcam, ou informe o caminho do arquivo de vídeo.
VIDEO_SOURCE = 0  

capture = cv.VideoCapture(VIDEO_SOURCE)

if not capture.isOpened():
    print(f"[ERRO] Não foi possível abrir a fonte de vídeo: {VIDEO_SOURCE}")
    sys.exit(1)

print("[INFO] Pressione qualquer tecla para encerrar a execução.")

# Kernel para operações morfológicas
kernel = np.ones((3, 3), np.uint8)

while True:

    isTrue, frame = capture.read()

    if not isTrue:
        print("[INFO] Fim do vídeo ou falha na leitura do frame. Encerrando.")
        break

    height, width = frame.shape[:2]
    frame_resized = cv.resize(
        frame,
        (width // 2, height // 2),
        interpolation=cv.INTER_AREA  
    )

    res_h, res_w = frame_resized.shape[:2]
    margin_y = res_h // 4
    margin_x = res_w // 4
    y1, y2 = margin_y, res_h - margin_y
    x1, x2 = margin_x, res_w - margin_x

    roi = frame_resized[y1:y2, x1:x2]

    roi_gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)

    roi_blur = cv.GaussianBlur(roi_gray, (7, 7), 0)
    roi_canny = cv.Canny(roi_blur, threshold1=50, threshold2=150)

    roi_dilated = cv.dilate(roi_canny, kernel, iterations=2)
    roi_eroded  = cv.erode(roi_dilated, kernel, iterations=2)

    cv.rectangle(
        frame_resized,
        (x1, y1), (x2, y2),
        color=(0, 255, 0),
        thickness=2
    )

    cv.putText(
        frame_resized,
        "Inspecao Ativa",
        org=(10, 30),
        fontFace=cv.FONT_HERSHEY_TRIPLEX,
        fontScale=0.8,
        color=(0, 255, 0),
        thickness=1,
        lineType=cv.LINE_AA
    )

    cv.imshow("Frame Principal - Anotado", frame_resized)
    cv.imshow("ROI - Bordas (Canny + Morfologia)", roi_eroded)

    if cv.waitKey(20) != -1:
        print("[INFO] Tecla pressionada. Encerrando.")
        break

capture.release()
cv.destroyAllWindows()
print("[INFO] Recursos liberados. Programa encerrado com sucesso.")