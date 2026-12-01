# Materiales para Google Colab

## Abrir el cuaderno

https://colab.research.google.com/github/aresrc/machine_learning_prediccion_puntaje_SI_Grupo_5/blob/main/PAES_M1_Colab.ipynb

También puedes descargar PAES_Colab_descarga.zip, extraerlo y subir el archivo PAES_M1_Colab.ipynb desde Archivo → Subir cuaderno en Colab.

Ejecuta las celdas en orden. Si el modelo preentrenado no está disponible, continúa hasta la celda 4 para guardar tu perfil. En la celda 5, selecciona juntos los dos archivos CSV. La celda 6 entrena los modelos y la 7 muestra las métricas y genera la predicción.

## Descargar archivos

- [ZIP con el cuaderno y ambos CSV](PAES_Colab_descarga.zip)
- [puntajes_2026.csv](puntajes_2026.csv)
- [socioeconomico_2026.csv](socioeconomico_2026.csv)
- [Cuaderno](../PAES_M1_Colab.ipynb)

En la página de cada archivo de GitHub utiliza Download raw file para descargarlo.

## Datos de esta corrida

Los CSV preparados proceden de las bases públicas ArchivoB_Adm2026REG.csv y ArchivoC_Adm2026REG.csv, de Admisión 2026 del DEMRE. Cada archivo preparado tiene 317.700 registros. Se conservan las columnas necesarias para el modelado y el identificador de cruce, adaptado de ID_aux a MRUN. La etiqueta es MATE1_REG_ACTUAL.

El programa conserva 244.676 puntajes válidos, con 195.740 casos para entrenamiento y 48.936 para prueba. El código 99 del ingreso familiar se procesa como SIN_DATO.

Fuente de los originales https://portal-transparencia.demre.cl/portal-base-datos

El ZIP tiene aproximadamente 5,8 MB. La corrida de referencia obtiene MAE de prueba de 86,21 puntos con HistGradientBoosting y una predicción de 659,41 para el perfil incluido.

La estructura del cuaderno y los comandos de entrenamiento se verificaron en Python 3.12 con las versiones de requirements.txt. No se abrió una sesión de Google Colab durante esa comprobación.
