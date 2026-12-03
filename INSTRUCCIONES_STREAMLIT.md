# Guía para la app de Streamlit

Proyecto final de Aprendizaje Automático · Opción C: pose y comandos.
Sustentación: viernes 4 y sábado 5 de diciembre de 2026.

## Qué está hecho y qué falta

**Hecho (Steven):**

- Dataset propio de keypoints: 3 personas, 7 gestos, 8400 muestras.
- MLP entrenado en Keras. Archivo: `mlp_gestos.keras` (ya se los pasé).
- Métricas y matrices de confusión (están en el notebook).

**Falta (ustedes):**

1. Crear el repositorio.
2. Hacer la app de Streamlit que use la cámara en vivo.
3. Escribir el README con las instrucciones de ejecución.

## 1. Repositorio

Creen un repositorio en GitHub y agréguenme como colaborador. Estructura propuesta:

```
proyecto-yolo-pose/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                  <- la app de Streamlit (ustedes)
├── modelo/
│   └── mlp_gestos.keras    <- los pesos que les pasé (ustedes)
├── capturar.py             <- script de captura (lo subo yo)
├── MLP_POSE_ENTREGA_FINAL.ipynb   <- entrenamiento (lo subo yo)
└── datos/
    ├── keypoints.csv       <- dataset (lo subo yo)
    └── fotos/              <- fotos de ejemplo (lo subo yo)
```

`.gitignore` mínimo:

```
.venv/
__pycache__/
.DS_Store
yolo11n-pose.pt
```

`yolo11n-pose.pt` no hace falta subirlo: Ultralytics lo descarga solo la primera vez.

Ojo: las fotos de `datos/fotos/` muestran nuestras caras. Si prefieren que no queden públicas, dejen el repositorio privado y agreguen al profesor como colaborador.

## 2. Instalación

Usen **Python 3.11 o 3.12**. TensorFlow puede no instalar en versiones más nuevas.

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
ultralytics
opencv-python
streamlit
tensorflow
pyautogui; sys_platform != "darwin"
```

El modelo se guardó con Keras 3.13. Si al cargarlo sale un error de versión, actualicen con `pip install -U tensorflow keras`.

## 3. Cómo funciona (el flujo completo)

```
cámara -> espejo -> YOLO Pose -> 17 keypoints -> normalizar -> 26 números -> MLP -> gesto -> comando
```

## 4. El contrato del modelo (NO cambiar nada de esto)

El MLP solo funciona si en vivo se le dan los datos **exactamente igual** que en el entrenamiento. Si algo de esta sección cambia, el modelo predice mal aunque no dé ningún error.

**Entrada:** un arreglo de forma `(1, 26)`.
**Salida:** 7 probabilidades (softmax), en este orden:

```python
CLASES = ["neutro", "derecho_arriba", "izquierdo_arriba", "brazos_T",
          "manos_cadera", "brazos_X", "ambos_arriba"]
```

Pasos obligatorios, en este orden:

1. **Voltear el frame en espejo** antes de pasarlo a YOLO: `frame = cv2.flip(frame, 1)`. Así se grabó el dataset; sin esto, derecha e izquierda quedan cruzadas.
2. **Usar el mismo modelo de pose:** `yolo11n-pose.pt`.
3. **Si hay varias personas,** tomar la de la caja más grande.
4. **Revisar los hombros** (puntos 5 y 6). Si la confianza de alguno es menor a 0.5, no predecir nada en ese frame.
5. **Normalizar:** restar el punto medio de los hombros y dividir por el ancho de hombros.
6. **Usar solo los puntos 0 a 12** (cabeza, hombros, codos, muñecas, caderas), en el orden `x0, y0, x1, y1, ..., x12, y12`. No van las confianzas ni las piernas.
7. **No aplicar ningún escalador** adicional (no se usó StandardScaler).

Función de referencia. Cópienla tal cual:

```python
import numpy as np

def keypoints_a_entrada(resultado):
    """Recibe el resultado de YOLO Pose para un frame y devuelve un arreglo
    (1, 26) listo para el MLP, o None si no hay persona o no se ven los hombros."""
    kp = resultado.keypoints
    if kp is None or kp.conf is None or len(kp.conf) == 0:
        return None

    # persona con la caja más grande
    cajas = resultado.boxes.xywh.cpu().numpy()
    i = int((cajas[:, 2] * cajas[:, 3]).argmax())
    xy = kp.xy[i].cpu().numpy()      # (17, 2) en píxeles
    conf = kp.conf[i].cpu().numpy()  # (17,)

    # hombros: puntos 5 y 6
    if conf[5] < 0.5 or conf[6] < 0.5:
        return None

    centro = (xy[5] + xy[6]) / 2
    ancho = np.linalg.norm(xy[5] - xy[6])
    if ancho < 1:
        return None

    puntos = (xy[:13] - centro) / ancho          # (13, 2)
    return puntos.reshape(1, 26).astype("float32")
```

## 5. Gestos y comandos

Controlamos música. Cada gesto dispara un comando:

| Gesto | Cómo se hace | Comando |
|---|---|---|
| neutro | Brazos abajo, normal | ninguno |
| derecho_arriba | Brazo derecho **extendido hacia el lado**, a la altura del hombro | siguiente canción |
| izquierdo_arriba | Brazo izquierdo **extendido hacia el lado** | canción anterior |
| ambos_arriba | Los dos brazos rectos hacia arriba | reproducir / pausar |
| brazos_T | Los dos brazos abiertos en T | subir volumen |
| manos_cadera | Manos en la cadera | bajar volumen |
| brazos_X | Brazos cruzados en X sobre el pecho | silenciar |

Importante: aunque se llaman "arriba", `derecho_arriba` e `izquierdo_arriba` quedaron grabados con el brazo **horizontal hacia el lado** (media T). En la demo hay que hacerlos así.

## 6. Reglas para no disparar comandos por error

El modelo predice en cada frame y a veces se equivoca en frames sueltos. Antes de ejecutar un comando:

- **Umbral:** la probabilidad del gesto debe ser mayor a 0.9.
- **Permanencia:** el mismo gesto debe mantenerse unos 10 frames seguidos.
- **Pausa:** esperar al menos 1 segundo entre comandos.
- **Sin repetición:** un gesto no vuelve a disparar hasta que se suelte (pasar por otro gesto o neutro). La excepción es el volumen, que sí puede repetirse mientras se sostiene el gesto.
- **Interruptor:** un toggle "Ejecutar acciones reales", apagado al inicio, para probar el reconocimiento sin tocar la música.

## 7. Qué debe mostrar la app

El enunciado exige como mínimo:

- Video de la cámara **en vivo** (un video pregrabado o una imagen no valen).
- Los **keypoints** dibujados sobre la persona.
- El **comando reconocido**.

Recomendado además: la confianza del gesto, un historial de comandos ejecutados y sliders para el umbral y la cantidad de frames.

## 8. Esqueleto de `app.py`

Es un punto de partida, **no está probado**: ajústenlo y pruébenlo con la cámara.

```python
import time
from collections import deque

import cv2
import numpy as np
import streamlit as st
from tensorflow import keras
from ultralytics import YOLO

CLASES = ["neutro", "derecho_arriba", "izquierdo_arriba", "brazos_T",
          "manos_cadera", "brazos_X", "ambos_arriba"]
COMANDOS = {"derecho_arriba": "siguiente", "izquierdo_arriba": "anterior",
            "ambos_arriba": "play_pause", "brazos_T": "subir_volumen",
            "manos_cadera": "bajar_volumen", "brazos_X": "silenciar"}
REPETIBLES = ["subir_volumen", "bajar_volumen"]

# pegar aquí keypoints_a_entrada() de la sección 4
# pegar aquí ejecutar_comando() de la sección 9

@st.cache_resource
def cargar_modelos():
    return YOLO("yolo11n-pose.pt"), keras.models.load_model("modelo/mlp_gestos.keras")

st.title("Control de música por gestos")
yolo, mlp = cargar_modelos()

umbral = st.sidebar.slider("Confianza mínima", 0.5, 0.99, 0.90)
frames_necesarios = st.sidebar.slider("Frames seguidos", 3, 30, 10)
actuar = st.sidebar.toggle("Ejecutar acciones reales", value=False)
encendida = st.toggle("Encender cámara")

col_video, col_info = st.columns([3, 1])
video = col_video.empty()
caja_gesto = col_info.empty()
caja_comando = col_info.empty()
caja_historial = col_info.empty()

if encendida:
    cam = cv2.VideoCapture(0)
    historial = deque(maxlen=8)
    gesto_anterior, racha, disparado, ultimo = None, 0, False, 0.0
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                st.warning("No llega imagen de la cámara.")
                break
            frame = cv2.flip(frame, 1)                      # espejo, obligatorio
            resultado = yolo(frame, verbose=False)[0]
            vista = resultado.plot(boxes=False)             # dibuja los keypoints

            gesto, confianza = "sin persona", 0.0
            entrada = keypoints_a_entrada(resultado)
            if entrada is not None:
                probs = mlp(entrada, training=False).numpy()[0]
                gesto = CLASES[int(np.argmax(probs))]
                confianza = float(np.max(probs))

            # permanencia: contar frames seguidos con el mismo gesto confiable
            candidato = gesto if confianza >= umbral else None
            if candidato == gesto_anterior:
                racha += 1
            else:
                gesto_anterior, racha, disparado = candidato, 1, False

            comando = COMANDOS.get(candidato)
            ahora = time.time()
            if (comando and racha >= frames_necesarios and ahora - ultimo >= 1.0
                    and (not disparado or comando in REPETIBLES)):
                disparado, ultimo = True, ahora
                if actuar:
                    ejecutar_comando(comando)
                historial.appendleft(time.strftime("%H:%M:%S") + " · " + comando)

            video.image(vista, channels="BGR")
            caja_gesto.metric("Gesto", gesto, f"{confianza:.0%}")
            caja_comando.metric("Comando", comando if comando and racha >= frames_necesarios else "—")
            caja_historial.markdown("\n".join("- " + h for h in historial) or "_sin comandos_")
    finally:
        cam.release()
```

Notas:

- Se usa `mlp(entrada, training=False)` en vez de `mlp.predict(...)` porque `predict` es lento llamándolo frame por frame.
- Si la cámara 0 no es la correcta (en Mac a veces toma la del iPhone), prueben `cv2.VideoCapture(1)`.
- En Mac hay que dar permiso de cámara a la terminal: Ajustes del Sistema > Privacidad y seguridad > Cámara.

Para ejecutar:

```bash
streamlit run app.py
```

## 9. Ejecutar los comandos de música

```python
import platform
import subprocess

def ejecutar_comando(comando, app="Music"):   # app: "Music" o "Spotify"
    if platform.system() == "Darwin":         # macOS
        volumen = ("set v to (output volume of (get volume settings)) + ({})\n"
                   "if v > 100 then set v to 100\n"
                   "if v < 0 then set v to 0\n"
                   "set volume output volume v")
        guiones = {
            "play_pause": f'tell application "{app}" to playpause',
            "siguiente": f'tell application "{app}" to next track',
            "anterior": f'tell application "{app}" to previous track',
            "subir_volumen": volumen.format(10),
            "bajar_volumen": volumen.format(-10),
            "silenciar": "set volume output muted (not (output muted of (get volume settings)))",
        }
        subprocess.Popen(["osascript", "-e", guiones[comando]])
    else:                                     # Windows / Linux
        import pyautogui
        teclas = {"play_pause": "playpause", "siguiente": "nexttrack",
                  "anterior": "prevtrack", "subir_volumen": "volumeup",
                  "bajar_volumen": "volumedown", "silenciar": "volumemute"}
        pyautogui.press(teclas[comando])
```

En Mac, la primera vez el sistema pide permiso para que la terminal controle Music o Spotify. Tampoco está probado en Windows: verifíquenlo en el computador que se use para la demo.

## 10. Lista de verificación antes de la sustentación

- [ ] La app abre la cámara y dibuja el esqueleto.
- [ ] Con la persona en neutro, no se dispara ningún comando.
- [ ] Cada uno de los 6 gestos muestra su comando correcto (probar los tres integrantes).
- [ ] Derecha e izquierda no están cruzadas (si lo están, falta el espejo).
- [ ] Con "Ejecutar acciones reales" activo, la música responde.
- [ ] Probado en el computador y el salón de la demo, de pie a unos 2 m, con buena luz y caderas dentro del encuadre.
- [ ] README con instalación y ejecución.

## 11. Datos para la presentación

**Dataset:** propio, capturado con `capturar.py`. 3 personas, 7 clases (6 comandos + neutro), 4 tomas de 100 frames por persona y gesto: 8400 muestras. Tras la limpieza quedan 8159 (se quitaron 2 tomas mal etiquetadas y 41 frames con hombros mal detectados).

**Modelo:** YOLO11n-pose preentrenado (sin fine-tuning) + MLP 26 → 64 → 32 → 16 → 7, ReLU y softmax, Adam con learning rate 0.001, pérdida categorical crossentropy.

**Resultados:**

| Experimento | Accuracy |
|---|---|
| Mismas personas, toma no vista (75 % / 25 % por toma) | 99.5 % |
| Persona no vista (entrenar con 2, probar con 1) | 95.4 % |

**Limitaciones para mencionar:**

- Solo 3 personas y un lugar de grabación; con una persona nueva el accuracy baja unos 4 puntos.
- `manos_cadera` es el gesto más débil con persona no vista (recall 0.85).
- YOLO Pose no detecta dedos: los gestos son de brazos.
- Depende de que se vean los hombros y de que la persona esté de frente.
