# SVM Fashion Classifier

Aplicación web para clasificar prendas de vestir usando un modelo **SVM (Support Vector Machine)** entrenado sobre el dataset **Fashion-MNIST**. Permite subir una imagen y obtener predicciones en tiempo real con porcentaje de confianza.

## Demo

![Ejemplo de predicciones](examples_predicciones.png)

## Clases soportadas

| # | Clase | Emoji |
|---|-------|-------|
| 0 | Camiseta | 👕 |
| 1 | Pantalón | 👖 |
| 2 | Suéter | 🧥 |
| 3 | Vestido | 👗 |
| 4 | Abrigo | 🧣 |
| 5 | Sandalia | 👡 |
| 6 | Camisa | 👔 |
| 7 | Zapatilla | 👟 |
| 8 | Bolso | 👜 |
| 9 | Botín | 👢 |

## Tecnologías

- **Backend:** Python 3.11.9, Flask 3.0.3
- **ML:** scikit-learn 1.5.2 (SVM kernel RBF, PCA, StandardScaler)
- **Procesamiento de imágenes:** Pillow, NumPy
- **Frontend:** HTML5, CSS3, JavaScript (vanilla)
- **Producción:** Gunicorn, Render.com

## Instalación local

```bash
# 1. Clonar el repositorio
git clone <url-del-repo>
cd svm-fashion-classifier

# 2. Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
python app.py
```

Abrir el navegador en `http://localhost:5000`.

> **Nota:** El modelo entrenado (`svm_fashion_mnist.pkl`) y el dataset (`Fashion-MNIST.csv`) no se incluyen en el repositorio por su tamaño. Ver sección [Modelo y dataset](#modelo-y-dataset).

## Modelo y dataset

El modelo fue entrenado con el notebook `SVM (3) - copia.ipynb`. Para reproducirlo:

1. Descargar [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) y colocar el CSV en la raíz del proyecto.
2. Ejecutar el notebook completo — el pipeline incluye:
   - Muestreo de 25 000 ejemplos
   - Normalización con `StandardScaler`
   - Reducción de dimensionalidad con `PCA` (95 % de varianza)
   - Búsqueda de hiperparámetros con `RandomizedSearchCV`
3. El notebook guarda el modelo como `svm_fashion_mnist.pkl` automáticamente.

Precisión obtenida: **≥ 92 %** en el conjunto de prueba.

## Endpoints de la API

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/` | Interfaz web principal |
| POST | `/predict` | Recibe imagen, devuelve predicción JSON |
| GET | `/health` | Estado del servicio |

### Ejemplo de respuesta `/predict`

```json
{
  "prediction": "Zapatilla",
  "emoji": "👟",
  "confidence": 94.7,
  "top_3": [
    {"class": "Zapatilla", "emoji": "👟", "confidence": 94.7},
    {"class": "Sandalia",  "emoji": "👡", "confidence": 3.1},
    {"class": "Botín",     "emoji": "👢", "confidence": 2.2}
  ]
}
```

## Despliegue en Render

El proyecto incluye `render.yaml` para despliegue automático:

```bash
# El servicio se configura con:
# - Python 3.11.9
# - Build: pip install -r requirements.txt
# - Start: gunicorn app:app --workers 1 --timeout 120
```

1. Conectar el repositorio en [render.com](https://render.com).
2. Render detecta `render.yaml` y configura el servicio automáticamente.
3. Subir `svm_fashion_mnist.pkl` al servicio o usar almacenamiento externo.

## Estructura del proyecto

```
svm-fashion-classifier/
├── app.py                      # Backend Flask
├── templates/
│   └── index.html              # Interfaz web
├── requirements.txt            # Dependencias Python
├── Procfile                    # Config Heroku/Render
├── render.yaml                 # Config Render.com
├── SVM (3) - copia.ipynb       # Notebook de entrenamiento
├── examples_predicciones.png   # Imagen de ejemplo
├── svm_fashion_mnist.pkl       # Modelo entrenado (no en git)
└── Fashion-MNIST.csv           # Dataset (no en git)
```
