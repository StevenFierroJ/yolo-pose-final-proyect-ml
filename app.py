from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Lock
import time

import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer
from tensorflow import keras
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
POSE_PATH = ROOT / "yolo11n-pose" / "yolo11n-pose.pt"
GESTURE_PATH = ROOT / "Model" / "modelv1.h5"

CLASES = [
    "neutro",
    "derecho_arriba",
    "izquierdo_arriba",
    "brazos_T",
    "manos_cadera",
    "brazos_X",
    "ambos_arriba",
]
COMANDOS = {
    "derecho_arriba": "siguiente canción",
    "izquierdo_arriba": "canción anterior",
    "ambos_arriba": "reproducir / pausar",
    "brazos_T": "subir volumen",
    "manos_cadera": "bajar volumen",
    "brazos_X": "silenciar",
}
TECLAS = {
    "derecho_arriba": "nexttrack",
    "izquierdo_arriba": "prevtrack",
    "ambos_arriba": "playpause",
    "brazos_T": "volumeup",
    "manos_cadera": "volumedown",
    "brazos_X": "volumemute",
}
REPETIBLES = {"brazos_T", "manos_cadera"}


@st.cache_resource
def cargar_modelos():
    if not POSE_PATH.exists():
        raise FileNotFoundError(f"No encuentro los pesos de YOLO: {POSE_PATH}")
    if not GESTURE_PATH.exists():
        raise FileNotFoundError(f"No encuentro el modelo de gestos: {GESTURE_PATH}")
    pose = YOLO(str(POSE_PATH))
    mlp = keras.models.load_model(str(GESTURE_PATH))
    # Calienta ambos modelos antes de abrir WebRTC: la primera inferencia en CPU
    # puede tardar demasiado para el tiempo limite del procesador de video.
    pose(np.zeros((360, 640, 3), dtype=np.uint8), imgsz=320, max_det=5, verbose=False)
    mlp(np.zeros((1, 26), dtype=np.float32), training=False)
    return pose, mlp


def crear_estado():
    return {
        "lock": Lock(),
        "gesto": "Esperando cámara",
        "confianza": 0.0,
        "comando": "—",
        "racha": 0,
        "candidato": None,
        "disparado": False,
        "ultimo_comando": 0.0,
        "historial": deque(maxlen=8),
        "umbral": 0.90,
        "frames_necesarios": 10,
        "acciones_reales": False,
        "error": None,
    }


def keypoints_a_entrada(resultado):
    """Prepara los 26 valores de entrada en el mismo formato del entrenamiento."""
    kp = resultado.keypoints
    if kp is None or kp.conf is None or len(kp.conf) == 0:
        return None

    cajas = resultado.boxes.xywh.cpu().numpy()
    if len(cajas) == 0:
        return None

    i = int((cajas[:, 2] * cajas[:, 3]).argmax())
    xy = kp.xy[i].cpu().numpy()
    conf = kp.conf[i].cpu().numpy()

    if conf[5] < 0.5 or conf[6] < 0.5:
        return None

    centro = (xy[5] + xy[6]) / 2
    ancho = np.linalg.norm(xy[5] - xy[6])
    if ancho < 1:
        return None

    puntos = (xy[:13] - centro) / ancho
    return puntos.reshape(1, 26).astype("float32")


def ejecutar_comando(gesto):
    """Envía una tecla multimedia a Windows; solo se usa si se activa el interruptor."""
    import pyautogui

    pyautogui.press(TECLAS[gesto])


def crear_callback(pose, mlp, estado):
    def procesar(frame):
        imagen = frame.to_ndarray(format="bgr24")
        imagen = cv2.flip(imagen, 1)  # el dataset se capturó en espejo

        try:
            resultado = pose(imagen, imgsz=320, max_det=5, verbose=False)[0]
            vista = resultado.plot(boxes=False)
            entrada = keypoints_a_entrada(resultado)

            if entrada is None:
                gesto, confianza = "sin persona / hombros no visibles", 0.0
                candidato = None
            else:
                probabilidades = mlp(entrada, training=False).numpy()[0]
                indice = int(np.argmax(probabilidades))
                gesto = CLASES[indice]
                confianza = float(probabilidades[indice])
                candidato = gesto

            ahora = time.time()
            comando_detectado = "—"
            error = None

            with estado["lock"]:
                estado["error"] = None
                umbral = estado["umbral"]
                frames_necesarios = estado["frames_necesarios"]
                candidato_confiable = candidato if confianza >= umbral else None

                if candidato_confiable == estado["candidato"]:
                    estado["racha"] += 1
                else:
                    estado["candidato"] = candidato_confiable
                    estado["racha"] = 1 if candidato_confiable else 0
                    estado["disparado"] = False

                comando = COMANDOS.get(candidato_confiable)
                estable = estado["racha"] >= frames_necesarios
                repetible = candidato_confiable in REPETIBLES
                listo = ahora - estado["ultimo_comando"] >= 1.0

                if comando and estable:
                    comando_detectado = comando
                    if listo and (not estado["disparado"] or repetible):
                        ejecutar = estado["acciones_reales"]
                        try:
                            if ejecutar:
                                ejecutar_comando(candidato_confiable)
                            marca = "acción enviada" if ejecutar else "modo prueba"
                            estado["historial"].appendleft(
                                f"{datetime.now():%H:%M:%S} · {comando} ({marca})"
                            )
                            estado["ultimo_comando"] = ahora
                            estado["disparado"] = True
                            estado["error"] = None
                        except Exception as exc:
                            error = f"No se pudo enviar la tecla multimedia: {exc}"
                            estado["error"] = error

                estado["gesto"] = gesto
                estado["confianza"] = confianza
                estado["comando"] = comando_detectado
                if error:
                    estado["error"] = error

            texto = f"{gesto}  {confianza:.0%}"
            cv2.rectangle(vista, (10, 10), (min(vista.shape[1] - 10, 620), 52), (20, 20, 20), -1)
            cv2.putText(vista, texto, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)

            return type(frame).from_ndarray(vista, format="bgr24")
        except Exception as exc:
            with estado["lock"]:
                estado["error"] = f"{type(exc).__name__}: {exc}"
            return frame

    return procesar


st.set_page_config(page_title="Control de música por gestos", page_icon="🎵", layout="wide")
st.title("Control de música por gestos")
st.write("YOLO Pose detecta el esqueleto y el MLP reconoce el gesto. La cámara se procesa en vivo.")

with st.sidebar:
    st.header("Ajustes")
    umbral = st.slider("Confianza mínima", 0.50, 0.99, 0.90, 0.01)
    frames_necesarios = st.slider("Frames seguidos", 3, 30, 10)
    acciones_reales = st.toggle("Ejecutar acciones reales", value=False)
    st.caption("Déjalo apagado mientras verificas que los gestos se reconozcan bien.")

if "pose_estado" not in st.session_state:
    st.session_state.pose_estado = crear_estado()

estado = st.session_state.pose_estado
with estado["lock"]:
    estado["umbral"] = float(umbral)
    estado["frames_necesarios"] = int(frames_necesarios)
    estado["acciones_reales"] = bool(acciones_reales)

if not POSE_PATH.exists() or not GESTURE_PATH.exists():
    st.error("No encuentro uno de los dos modelos. Revisa la estructura de carpetas indicada al final.")
    st.code(f"YOLO: {POSE_PATH}\nGestos: {GESTURE_PATH}")
    st.stop()

with st.spinner("Cargando YOLO Pose y el clasificador de gestos..."):
    pose, mlp = cargar_modelos()

st.subheader("Cámara en vivo")
ctx = webrtc_streamer(
    key="camara-gestos",
    video_frame_callback=crear_callback(pose, mlp, estado),
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

col_gesto, col_comando, col_confianza = st.columns(3)
valor_gesto = col_gesto.empty()
valor_comando = col_comando.empty()
valor_confianza = col_confianza.empty()
panel_historial = st.empty()
panel_error = st.empty()

if not ctx.state.playing:
    st.info("Pulsa START VIDEO y permite el acceso a la cámara cuando el navegador lo solicite.")

while ctx.state.playing:
    with estado["lock"]:
        gesto = estado["gesto"]
        comando = estado["comando"]
        confianza = estado["confianza"]
        historial = list(estado["historial"])
        error = estado["error"]

    valor_gesto.metric("Gesto reconocido", gesto)
    valor_comando.metric("Comando", comando)
    valor_confianza.metric("Confianza", f"{confianza:.0%}")
    panel_historial.markdown("**Últimos comandos**\n\n" + ("\n".join(f"- {h}" for h in historial) or "_Aún no hay comandos_"))
    if error:
        panel_error.error(error)
    else:
        panel_error.empty()
    time.sleep(0.1)

st.caption("Comandos: brazo derecho al lado = siguiente; brazo izquierdo al lado = anterior; ambos arriba = reproducir/pausar; T = subir volumen; manos en cadera = bajar volumen; brazos en X = silenciar.")
