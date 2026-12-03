# Ejecutar la app de Streamlit en otro computador (Windows)

## Qué debe compartir quien entrega el proyecto

No basta con enviar solo app.py: la app necesita los dos modelos. Comparta la carpeta completa y asegúrese de que incluya:

- app.py
- requirements_streamlit.txt
- Model/modelv1.h5
- yolo11n-pose/yolo11n-pose.pt

Para la entrega del curso, puede incluir también datos, notebook y demás archivos del proyecto. No incluya la carpeta .venv: cada computador debe crear su propio entorno Python.

## Preparación en el otro computador

1. Instalar Python 3.12 de 64 bits.
2. Extraer la carpeta del proyecto en una ruta corta, por ejemplo:

    C:\yolo-pose-app

   Una ruta corta evita problemas de Windows al instalar PyTorch dentro de carpetas muy profundas o sincronizadas por OneDrive.
3. Abrir PowerShell dentro de C:\yolo-pose-app.
4. Ejecutar estos comandos, uno por uno:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r .\requirements_streamlit.txt
    .\.venv\Scripts\streamlit.exe run .\app.py --server.address localhost --server.port 8501

   La instalación descarga TensorFlow y PyTorch, por lo que puede tardar y requiere conexión a Internet la primera vez.
5. Cuando la terminal indique que el servidor inició, abrir en el navegador:

    http://localhost:8501

6. En la app, pulsar START y permitir el acceso a la cámara. Mantener Ejecutar acciones reales apagado durante las primeras pruebas.

## Comprobar los modelos y la estructura

La carpeta debe conservar esta estructura:

    C:\yolo-pose-app\
        app.py
        requirements_streamlit.txt
        Model\modelv1.h5
        yolo11n-pose\yolo11n-pose.pt

Los nombres y la ubicación de las carpetas Model y yolo11n-pose deben conservarse, porque app.py busca los modelos con esas rutas relativas.

## Detener la app

Pulsar STOP para detener la cámara. Para cerrar el servidor, volver a la ventana de PowerShell y pulsar Ctrl+C.

## Si la persona usa macOS o Linux

La instalación y el reconocimiento pueden requerir ajustes de plataforma. En particular, el envío de teclas multimedia está preparado para Windows; para controlar música en macOS/Linux, habría que adaptar esa función.
