"""Captura el dataset de gestos. Un solo paso:

    python capturar.py

Pide el nombre de quien posa y luego guía todo en pantalla: muestra qué
gesto hacer, cuenta regresiva, graba, y pasa al siguiente. No hay que
presionar nada. Con la tecla q se sale en cualquier momento (lo grabado
queda guardado).

Guarda:
    datos/keypoints.csv   una fila por frame: gesto, persona, toma y los
                          17 keypoints de YOLO Pose (x, y, confianza)
    datos/fotos/          una foto de ejemplo por toma
"""
import csv
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

GESTOS = [
    ("neutro", "Brazos abajo, normal"),
    ("derecho_arriba", "Brazo DERECHO arriba"),
    ("izquierdo_arriba", "Brazo IZQUIERDO arriba"),
    ("ambos_arriba", "LOS DOS brazos arriba"),
    ("brazos_T", "Brazos abiertos en T"),
    ("manos_cadera", "Manos en la cadera"),
    ("brazos_X", "Brazos cruzados en X sobre el pecho"),
]
RONDAS = 4              # veces que se repite cada gesto
FRAMES_POR_TOMA = 100   # muestras que se graban cada vez
SEG_PREPARACION = 10    # cuenta regresiva antes de grabar
VENTANA = "Captura de gestos (q salir, c cambiar camara)"

CARPETA = Path(__file__).parent / "datos"
CSV = CARPETA / "keypoints.csv"
FOTOS = CARPETA / "fotos"
FUENTE = cv2.FONT_HERSHEY_SIMPLEX


def texto(img, msg, y, color=(255, 255, 255), escala=0.9):
    cv2.putText(img, msg, (15, y), FUENTE, escala, (0, 0, 0), 5)
    cv2.putText(img, msg, (15, y), FUENTE, escala, color, 2)


def leer(cam, intentos=40):
    """Lee un frame; reintenta porque la cámara a veces tarda en entregar."""
    for _ in range(intentos):
        ok, frame = cam.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.05)
    return None


def camaras_mac():
    """En macOS: lista las cámaras por nombre, en el mismo orden que usa
    OpenCV (ordenadas por su identificador), con la integrada del Mac primero
    y el iPhone al final. Devuelve None si no se puede consultar."""
    try:
        import AVFoundation as AV
    except ImportError:
        return None
    disp = (list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo))
            + list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed)))
    disp.sort(key=lambda d: str(d.uniqueID()))
    orden = []
    for indice, d in enumerate(disp):
        nombre = str(d.localizedName())
        es_iphone = ("iphone" in nombre.lower()
                     or "iphone" in str(d.modelID()).lower()
                     or "Continuity" in str(d.deviceType()))
        integrada = "BuiltIn" in str(d.deviceType()) and not es_iphone
        print(f"  camara {indice}: {nombre}")
        orden.append((es_iphone, not integrada, indice))
    return [i for _, _, i in sorted(orden)]


def buscar_camaras():
    """Devuelve los índices de cámara a usar, la preferida primero. En Mac
    prefiere la cámara integrada; en otros sistemas, la más iluminada."""
    por_nombre = camaras_mac()
    if por_nombre:
        return por_nombre
    encontradas = []
    for indice in range(3):
        cam = cv2.VideoCapture(indice)
        if not cam.isOpened():
            cam.release()
            break  # los índices son consecutivos: no hay más cámaras
        frame = None
        for _ in range(15):  # deja que ajuste la exposición
            frame = leer(cam, 5)
        cam.release()
        if frame is not None:
            encontradas.append((float(frame.mean()), indice))
    return [i for _, i in sorted(encontradas, reverse=True)]


def main():
    if len(sys.argv) > 1:
        persona = sys.argv[1]
    else:
        persona = input("Nombre de quien va a posar: ").strip() or "anonimo"

    FOTOS.mkdir(parents=True, exist_ok=True)
    nuevo = not CSV.exists()
    archivo = open(CSV, "a", newline="")
    escritor = csv.writer(archivo)
    if nuevo:
        columnas = [f"{e}{i}" for i in range(17) for e in ("x", "y", "c")]
        escritor.writerow(["etiqueta", "persona", "toma"] + columnas)

    modelo = YOLO("yolo11n-pose.pt")
    print("Buscando camaras...")
    camaras = buscar_camaras()
    if not camaras:
        raise SystemExit(
            "\nNo se pudo abrir la camara.\nEn Mac: Ajustes del Sistema > "
            "Privacidad y seguridad > Camara, y activen la app desde la que "
            "corren este script (Terminal o Claude). Luego vuelvan a ejecutarlo.")

    cam = cv2.VideoCapture(camaras[0])
    print(f"Usando la camara {camaras[0]} (hay {len(camaras)}). "
          "Si no es la correcta, presionen c en la ventana de video.")
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA, 960, 540)
    cv2.setWindowProperty(VENTANA, cv2.WND_PROP_TOPMOST, 1)  # al frente

    tomas = [(r, g) for r in range(RONDAS) for g in GESTOS]
    guardadas = 0
    salir = False

    for n, (ronda, (gesto, instruccion)) in enumerate(tomas, 1):
        toma = f"{persona}_{gesto}_{int(time.time())}"
        inicio = time.time()
        grabadas = 0

        while grabadas < FRAMES_POR_TOMA:
            frame = leer(cam)
            if frame is None:
                print("La camara dejo de entregar imagen.")
                salir = True
                break
            frame = cv2.flip(frame, 1)  # espejo
            res = modelo(frame, verbose=False)[0]
            vista = res.plot(boxes=False)

            texto(vista, f"Toma {n}/{len(tomas)}  (ronda {ronda + 1} de {RONDAS})", 35,
                  escala=0.7)
            texto(vista, instruccion, 80, (0, 255, 255), 1.1)

            falta = SEG_PREPARACION - (time.time() - inicio)
            kp = res.keypoints
            hay_persona = kp is not None and kp.conf is not None and len(kp.conf) > 0

            if falta > 0:
                texto(vista, f"Preparate... {int(falta) + 1}", 130, (0, 200, 255), 1.2)
            elif not hay_persona:
                texto(vista, "No te veo: ponte frente a la camara", 130, (0, 0, 255))
            else:
                # persona más grande de la imagen
                cajas = res.boxes.xywh.cpu().numpy()
                i = int((cajas[:, 2] * cajas[:, 3]).argmax())
                xy = kp.xy[i].cpu().numpy()
                conf = kp.conf[i].cpu().numpy()
                fila = [f"{v:.4f}" for p, c in zip(xy, conf) for v in (p[0], p[1], c)]
                escritor.writerow([gesto, persona, toma] + fila)
                if grabadas == 0:
                    cv2.imwrite(str(FOTOS / f"{toma}.jpg"), vista)
                grabadas += 1
                guardadas += 1
                texto(vista, f"GRABANDO {grabadas}/{FRAMES_POR_TOMA} - muevete un poco",
                      130, (0, 0, 255))

            cv2.imshow(VENTANA, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                print("Se presiono q: captura detenida.")
                salir = True
                break
            if tecla == ord("c") and len(camaras) > 1:
                camaras.append(camaras.pop(0))  # pasa a la siguiente cámara
                cam.release()
                cam = cv2.VideoCapture(camaras[0])
                inicio = time.time()  # reinicia la cuenta regresiva

        archivo.flush()
        if salir:
            break

    archivo.close()
    cam.release()
    cv2.destroyAllWindows()
    print(f"\nListo. Se guardaron {guardadas} muestras de {persona} en {CSV}")
    print(f"Fotos de ejemplo en {FOTOS}")


if __name__ == "__main__":
    main()
