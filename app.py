import os
import io
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template
from PIL import Image

app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'svm_fashion_mnist.pkl')

print("Cargando modelo...", flush=True)
pipeline  = joblib.load(MODEL_PATH)
svm_model = pipeline['svm']
scaler    = pipeline['scaler']
pca       = pipeline['pca']
print("Modelo listo.", flush=True)

CLASS_NAMES  = ['Camiseta', 'Pantalón', 'Suéter', 'Vestido', 'Abrigo',
                'Sandalia', 'Camisa', 'Zapatilla', 'Bolso', 'Botín']
CLASS_EMOJIS = ['👕', '👖', '🧥', '👗', '🧥', '👡', '👔', '👟', '👜', '👢']


def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('L')
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img, dtype=np.float64).flatten().reshape(1, -1)
    # Fashion-MNIST tiene fondo oscuro; si la imagen tiene fondo claro la invertimos
    if arr.mean() > 127:
        arr = 255.0 - arr
    arr_scaled = scaler.transform(arr)
    arr_pca    = pca.transform(arr_scaled)
    return arr_pca


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No se recibió ninguna imagen'}), 400

    file = request.files['image']
    if not file or file.filename == '':
        return jsonify({'error': 'Archivo vacío'}), 400

    try:
        features = preprocess(file.read())
        pred_idx = int(svm_model.predict(features)[0])

        scores   = svm_model.decision_function(features)[0]
        exp_s    = np.exp(scores - scores.max())
        probs    = exp_s / exp_s.sum()

        top3_idx = np.argsort(probs)[::-1][:3]
        top3     = [
            {
                'name':       CLASS_NAMES[i],
                'emoji':      CLASS_EMOJIS[i],
                'confidence': round(float(probs[i]) * 100, 1),
            }
            for i in top3_idx
        ]

        return jsonify({
            'prediction': CLASS_NAMES[pred_idx],
            'emoji':      CLASS_EMOJIS[pred_idx],
            'confidence': round(float(probs[pred_idx]) * 100, 1),
            'top3':       top3,
        })

    except Exception as e:
        return jsonify({'error': f'Error al procesar la imagen: {str(e)}'}), 500


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
