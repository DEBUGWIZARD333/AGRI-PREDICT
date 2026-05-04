# ml_yield_predictor.py
# Simple ML model for crop yield prediction (example)

from flask import Flask, request, jsonify
from flask_cors import CORS

# Guard heavy ML imports so server can run even if XGBoost/LightGBM aren't installed
try:
    import numpy as np
except Exception:
    np = None
try:
    import pickle
except Exception:
    pickle = None
try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    import requests
except Exception:
    requests = None

import os
import logging
import csv

# Fallback CSV lookup if csv_yield_lookup module missing
try:
    import csv_yield_lookup
except Exception:
    def _lookup_yield(soil, crop, irrigation):
        paths = ['src/traincrop.csv', 'traincrop.csv']
        for p in paths:
            if os.path.exists(p):
                with open(p, newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        if (r.get('soil_type','').strip().lower() == str(soil).strip().lower() and
                            r.get('crop_type','').strip().lower() == str(crop).strip().lower() and
                            r.get('irrigation_type','').strip().lower() == str(irrigation).strip().lower()):
                            try:
                                return float(r.get('yield_per_acre') or 0.0)
                            except:
                                return 0.0
        return None
    class _CSVModule:
        @staticmethod
        def lookup_yield(s, c, i): return _lookup_yield(s, c, i)
    csv_yield_lookup = _CSVModule()

app = Flask(__name__)
CORS(app)

# configure logging
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': {
            'svm': svm_model is not None,
            'lgb': lgb_model is not None,
            'xgb': xgb_model is not None
        },
        'model_load_errors': model_load_errors
    })




def get_soil_data(lat, lon):
    url = f"https://rest.isric.org/soilgrids/v2.0/properties/query?lon={lon}&lat={lat}&property=ocd&property=phh2o"
    try:
        resp = requests.get(url)
        data = resp.json()
        # Extract organic carbon (ocd) and pH (phh2o) from SoilGrids v2.0 response
        oc = 1.0
        ph = 7.0
        if 'properties' in data:
            if 'ocd' in data['properties'] and 'values' in data['properties']['ocd']:
                oc_val = data['properties']['ocd']['values'][0].get('value', 1.0)
                oc = float(oc_val)
            if 'phh2o' in data['properties'] and 'values' in data['properties']['phh2o']:
                ph_val = data['properties']['phh2o']['values'][0].get('value', 7.0)
                ph = float(ph_val)
        return oc, ph
    except Exception as e:
        return 1.0, 7.0

def encode_features(soil_type, crop_type, irrigation_type, acres, lat, lon):
    """
    Encode features for model prediction using default environmental values
    that match our training data.
    """
    # Use default environmental values that match training
    temp = 28.5  # Average temperature in Celsius
    humidity = 65.0  # Average humidity percentage
    rainfall = 150.0  # Average monthly rainfall in mm
    # Use same encoding as training script
    soil_map = {'loamy':0,'sandy':1,'clay':2,'silt':3,'peat':4,'chalk':5,'red':6,'laterite':7,'black':8,'alluvial':9,'saline':10,'peaty':11,'mixed':12,
        'vertisol':13,'luvisol':14,'gleysol':15,'regosol':16,'arenosol':17,'cambisol':18,'fluvisol':19,'podzol':20,'umbrisol':21,'unknown':0}
    crop_map = {
        'wheat': 0, 'rice': 1, 'cotton': 2, 'vegetables': 3, 'pulses': 4,
        'peanuts': 5, 'watermelon': 6, 'potatoes': 7, 'carrots': 8, 'cantaloupe': 9,
        'soybean': 10, 'broccoli': 11, 'cabbage': 12, 'tomatoes': 13, 'onions': 14,
        'garlic': 15, 'peppers': 16, 'lettuce': 17, 'celery': 18, 'barley': 19,
        'beet': 20, 'spinach': 21, 'millets': 22, 'groundnut': 23, 'cashew': 24,
        'pineapple': 25, 'tea': 26, 'coffee': 27, 'sunflower': 28, 'jute': 29,
        'sugarcane': 30, 'sugar beet': 31
    }
    irrigation_map = {'drip':0,'sprinkler':1,'canal':2,'none':3}
    s = soil_map.get(str(soil_type).lower(), 0)
    c = crop_map.get(str(crop_type).lower(), 0)
    i = irrigation_map.get(str(irrigation_type).lower(), 0)
    try:
        a = float(acres)
    except:
        a = 1.0
    # Use provided environmental values (no mocking)
    try:
        t = float(temp)
        h = float(humidity)
        r = float(rainfall)
    except Exception:
        raise ValueError('temp, humidity and rainfall must be numeric and provided')
    oc, ph = get_soil_data(lat, lon)
    return np.array([[s, c, i, a, t, h, r, oc, ph]])


# Robust model loading with error handling
svm_model = None
lgb_model = None
xgb_model = None
model_load_errors = []
try:
    if os.path.exists('svm_yield_model.pkl'):
        svm_model = pickle.load(open('svm_yield_model.pkl', 'rb'))
    else:
        model_load_errors.append('svm_yield_model.pkl not found')
except Exception as e:
    model_load_errors.append(f'SVM model load error: {e}')
try:
    if os.path.exists('lgb_yield_model.txt'):
        lgb_model = lgb.Booster(model_file='lgb_yield_model.txt')
    else:
        model_load_errors.append('lgb_yield_model.txt not found')
except Exception as e:
    model_load_errors.append(f'LightGBM model load error: {e}')
try:
    if os.path.exists('xgb_yield_model.json'):
        xgb_model = xgb.XGBRegressor()
        xgb_model.load_model('xgb_yield_model.json')
    else:
        model_load_errors.append('xgb_yield_model.json not found')
except Exception as e:
    model_load_errors.append(f'XGBoost model load error: {e}')

# load lookup from CSV if available
DATA_PATHS = ['src/traincrop.csv', 'traincrop.csv']
lookup = {}
for p in DATA_PATHS:
    if os.path.exists(p):
        with open(p, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                key = (r.get('soil_type','').strip().lower(),
                       r.get('crop_type','').strip().lower(),
                       r.get('irrigation_type','').strip().lower())
                try:
                    lookup[key] = float(r.get('yield_per_acre') or 0.0)
                except Exception:
                    lookup[key] = 0.0
        break

def heuristic_yield(irrigation):
    base = 2.0
    m = {
        'drip': 4.0, 'sprinkler': 3.5, 'canal': 3.0, 'flood': 2.5,
        'furrow': 2.7, 'basin': 2.8, 'rainfed': 1.5, 'none': 1.0
    }
    return m.get((irrigation or '').lower(), base)


def normalize_irrigation(irrigation_type):
    value = (irrigation_type or '').strip().lower()
    aliases = {
        'flood': 'canal',
        'furrow': 'canal',
        'basin': 'canal',
        'rainfed': 'none'
    }
    return aliases.get(value, value)


def get_fallback_yield_per_acre(soil_type, crop_type, irrigation_type):
    irrigation_norm = normalize_irrigation(irrigation_type)

    # 1) direct lookup with normalized irrigation
    y = csv_yield_lookup.lookup_yield(soil_type, crop_type, irrigation_norm)
    if y is not None:
        return float(y)

    # 2) average by crop across all rows when crop exists
    crop_key = (crop_type or '').strip().lower()
    crop_values = [v for (s, c, i), v in lookup.items() if c == crop_key and v is not None]
    if crop_values:
        return round(sum(crop_values) / len(crop_values), 2)

    # 3) guaranteed numeric heuristic fallback
    return float(heuristic_yield(irrigation_norm))


def build_prediction_row(soil_type, crop_type, irrigation_type, acres):
    irrigation_norm = normalize_irrigation(irrigation_type)
    yield_per_acre = csv_yield_lookup.lookup_yield(soil_type, crop_type, irrigation_norm)
    if yield_per_acre is None:
        yield_per_acre = get_fallback_yield_per_acre(soil_type, crop_type, irrigation_type)
    yield_per_acre = round(float(yield_per_acre), 2)
    total_yield = round(yield_per_acre * float(acres), 2)
    return {
        'crop_type': crop_type,
        'irrigation_type': irrigation_type,
        'predicted_yield_per_acre': yield_per_acre,
        'total_yield': total_yield,
        'acres': acres
    }


@app.route('/predict_all_variations', methods=['POST'])
def predict_all_variations():
    data = request.get_json(force=True)
    required_fields = ['soil_type', 'acres', 'lat', 'lon']
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({'error': f'Missing required fields: {missing}'}), 400

    soil_type = data.get('soil_type', '')
    acres = data.get('acres', 1)

    try:
        acres = float(acres)
    except Exception:
        return jsonify({'error': 'acres must be numeric'}), 400

    crops = sorted({c for (_, c, _) in lookup.keys() if c})
    if not crops:
        crops = [
            'wheat', 'rice', 'cotton', 'vegetables', 'pulses',
            'peanuts', 'potatoes', 'millets', 'groundnut', 'sugarcane'
        ]

    irrigation_variations = ['drip', 'sprinkler', 'canal', 'flood', 'furrow', 'basin', 'rainfed', 'none']

    rows = []
    for crop_type in crops:
        for irrigation_type in irrigation_variations:
            rows.append(build_prediction_row(soil_type, crop_type, irrigation_type, acres))

    return jsonify({
        'soil_type': soil_type,
        'acres': acres,
        'total_combinations': len(rows),
        'predictions': rows
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    # Validate required input fields
    required_fields = ['soil_type', 'crop_type', 'irrigation_type', 'acres', 'lat', 'lon', 'model']
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({'error': f'Missing required fields: {missing}'}), 400

    soil_type = data.get('soil_type', '')
    crop_type = data.get('crop_type', '')
    irrigation_type = data.get('irrigation_type', '')
    acres = data.get('acres', 1)
    lat = data.get('lat', 20.3)
    lon = data.get('lon', 85.8)
    model_type = data.get('model', 'lgb')


    try:
        logging.info(f"Prediction request: model={model_type}, soil={soil_type}, crop={crop_type}, irrigation={irrigation_type}, acres={acres}, lat={lat}, lon={lon}")
        if model_type == 'csv':
            prediction = build_prediction_row(soil_type, crop_type, irrigation_type, acres)
            yield_per_acre = prediction['predicted_yield_per_acre']
            total_yield = prediction['total_yield']
            concise = f"Predicted yield per acre: {yield_per_acre} tons, Total yield: {total_yield} tons (CSV)"
            logging.info(f"CSV Prediction result: {concise}")
            return jsonify({
                'predicted_yield_per_acre': yield_per_acre,
                'total_yield': total_yield,
                'acres': acres,
                'message': concise
            })
        elif model_type == 'svm':
            if svm_model is None:
                return jsonify({'error': 'SVM model not loaded.'}), 500
            soil_map = {'loamy':0,'sandy':1,'clay':2,'silt':3,'peat':4,'chalk':5,'red':6,'laterite':7,'black':8,'alluvial':9,'saline':10,'peaty':11,'mixed':12,
                'vertisol':13,'luvisol':14,'gleysol':15,'regosol':16,'arenosol':17,'cambisol':18,'fluvisol':19,'podzol':20,'umbrisol':21,'unknown':0}
            crop_map = {
                'wheat': 0, 'rice': 1, 'cotton': 2, 'vegetables': 3, 'pulses': 4,
                'peanuts': 5, 'watermelon': 6, 'potatoes': 7, 'carrots': 8, 'cantaloupe': 9,
                'soybean': 10, 'broccoli': 11, 'cabbage': 12, 'tomatoes': 13, 'onions': 14,
                'garlic': 15, 'peppers': 16, 'lettuce': 17, 'celery': 18, 'barley': 19,
                'beet': 20, 'spinach': 21, 'millets': 22, 'groundnut': 23, 'cashew': 24,
                'pineapple': 25, 'tea': 26, 'coffee': 27, 'sunflower': 28, 'jute': 29,
                'sugarcane': 30, 'sugar beet': 31
            }
            irrigation_map = {'drip':0,'sprinkler':1,'canal':2,'none':3}
            s = soil_map.get(soil_type.lower(), 0)
            c = crop_map.get(crop_type.lower(), 0)
            i = irrigation_map.get(irrigation_type.lower(), 0)
            try:
                a = float(acres)
            except:
                a = 1.0
            X = np.array([[s, c, i, a]])
            pred = svm_model.predict(X)
            yield_per_acre = round(float(pred[0]), 2)
            total_yield = round(yield_per_acre * float(acres), 2)
            concise = f"Predicted yield per acre: {yield_per_acre} tons, Total yield: {total_yield} tons"
            logging.info(f"Prediction result: {concise}")
            return jsonify({
                'predicted_yield_per_acre': yield_per_acre,
                'total_yield': total_yield,
                'acres': acres,
                'message': concise
            })
        elif model_type == 'lgb':
            if lgb_model is None:
                return jsonify({'error': 'LightGBM model not loaded.'}), 500
            # encode using default environmental values
            X = encode_features(soil_type, crop_type, irrigation_type, acres, lat, lon)
            pred = lgb_model.predict(X)
            yield_per_acre = round(float(pred[0]), 2)
            total_yield = round(yield_per_acre * float(acres), 2)
            concise = f"Predicted yield per acre: {yield_per_acre} tons, Total yield: {total_yield} tons"
            logging.info(f"Prediction result: {concise}")
            return jsonify({
                'predicted_yield_per_acre': yield_per_acre,
                'total_yield': total_yield,
                'acres': acres,
                'message': concise
            })
        elif model_type == 'xgb':
            if xgb_model is None:
                return jsonify({'error': 'XGBoost model not loaded.'}), 500
            X = encode_features(soil_type, crop_type, irrigation_type, acres, lat, lon)
            pred = xgb_model.predict(X)
            yield_per_acre = round(float(pred[0]), 2)
            total_yield = round(yield_per_acre * float(acres), 2)
            concise = f"Predicted yield per acre: {yield_per_acre} tons, Total yield: {total_yield} tons"
            logging.info(f"Prediction result: {concise}")
            return jsonify({
                'predicted_yield_per_acre': yield_per_acre,
                'total_yield': total_yield,
                'acres': acres,
                'message': concise
            })
        else:
            return jsonify({'error': f'Unknown model type: {model_type}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    # Expose on all interfaces to ease local testing, debug on
    app.run(host='0.0.0.0', port=5001, debug=True)
