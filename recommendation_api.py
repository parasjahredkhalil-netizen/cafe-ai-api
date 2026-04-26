"""
Community Bar & Cafe - AI Recommendation API
This Flask server provides product recommendations based on user order history
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import os
import time
from collections import OrderedDict
import logging
import functools

app = Flask(__name__)
CORS(app)  # Allow requests from your PHP website

# Logging / profiling setup
LOG_LEVEL = os.environ.get('RECOMMENDER_LOG_LEVEL', 'INFO').upper()
logger = logging.getLogger('recommender')
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

def timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = (time.time() - start) * 1000.0
            logger.info(f"{func.__name__} took {elapsed:.1f} ms")
    return wrapper

MODEL_PATH = os.path.join('models', 'recommendation_model.pkl')
ENCODER_PATH = os.path.join('models', 'label_encoder.pkl')
USE_ML_MODEL = False
recommendation_model = None
label_encoder = None

# In-memory TTL cache to avoid repeated model/prediction overhead for identical context
CACHE_TTL = 120  # seconds
CACHE_MAX_SIZE = 1024
RECOMMENDATION_CACHE = OrderedDict()

# Menu items from your database
MENU_ITEMS = [
    "iced spanish latte", "smoked bacon carbonara", "iced seasalt latte",
    "spaghetti in meatsauce", "iced caramel macchiato", "french fries",
    "beef quesadilla", "iced americano", "matcha latte", "pistachio latte",
    "soda pop apple", "soda pop peach", "soda pop grapes", "cheesy shanghai bites",
    "mango shake", "fried chicken sandwich", "chori sandwich", "bacon sandwich",
    "bacon and cheese poppers", "nachos and cheese"
]


def load_ml_model():
    global USE_ML_MODEL, recommendation_model, label_encoder
    # Ensure models directory exists (where we prefer to store encoder files)
    models_dir = os.path.dirname(ENCODER_PATH)
    if models_dir and not os.path.exists(models_dir):
        try:
            os.makedirs(models_dir, exist_ok=True)
        except Exception as exc:
            print(f'⚠️ Could not create models directory {models_dir}: {exc}')

    # If model/encoder exist at legacy location, move them into models dir
    legacy_encoder = 'label_encoder.pkl'
    legacy_model = 'recommendation_model.pkl'
    try:
        if not os.path.exists(ENCODER_PATH) and os.path.exists(legacy_encoder):
            os.replace(legacy_encoder, ENCODER_PATH)
            print(f'➡️ Moved encoder {legacy_encoder} -> {ENCODER_PATH}')
    except Exception as exc:
        print(f'⚠️ Failed to move legacy encoder file: {exc}')

    try:
        if not os.path.exists(MODEL_PATH) and os.path.exists(legacy_model):
            os.replace(legacy_model, MODEL_PATH)
            print(f'➡️ Moved model {legacy_model} -> {MODEL_PATH}')
    except Exception as exc:
        print(f'⚠️ Failed to move legacy model file: {exc}')

    # Load model and encoder if both are present
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                recommendation_model = pickle.load(f)
            with open(ENCODER_PATH, 'rb') as f:
                label_encoder = pickle.load(f)
            USE_ML_MODEL = True
            logger.info(f'✅ Loaded ML model from {MODEL_PATH} and encoder from {ENCODER_PATH}')
        except Exception as exc:
            USE_ML_MODEL = False
            logger.exception(f'⚠️ Failed to load ML model: {exc}')
    else:
        # Fallback: try legacy encoder location if present
        if os.path.exists(MODEL_PATH) and os.path.exists(legacy_encoder):
            try:
                with open(MODEL_PATH, 'rb') as f:
                    recommendation_model = pickle.load(f)
                with open(legacy_encoder, 'rb') as f:
                    label_encoder = pickle.load(f)
                USE_ML_MODEL = True
                logger.info(f'✅ Loaded ML model from {MODEL_PATH} and encoder from legacy {legacy_encoder}')
            except Exception as exc:
                USE_ML_MODEL = False
                logger.exception(f'⚠️ Failed to load ML model from legacy encoder: {exc}')
        else:
            logger.warning('⚠️ Model files not found, using fallback recommendations')


def get_ml_recommendations(payload, limit=3):
    # Simple cache key based on user context and whether ML is enabled
    def _make_cache_key(p, use_ml, lim):
        parts = [
            str(p.get('last_item', '')).lower(),
            str(p.get('second_last_item', '')).lower(),
            str(p.get('time_of_day', '')).lower(),
            str(p.get('day_of_week', '')).lower(),
            str(int(p.get('total_orders', 0))),
            str(use_ml),
            str(lim)
        ]
        return '|'.join(parts)

    key = _make_cache_key(payload, USE_ML_MODEL, limit)
    now = time.time()

    # Return cached if present and fresh
    if key in RECOMMENDATION_CACHE:
        entry = RECOMMENDATION_CACHE[key]
        if now - entry['time'] < CACHE_TTL:
            # mark as recently used
            try:
                RECOMMENDATION_CACHE.move_to_end(key)
            except Exception:
                pass
            logger.debug(f'cache hit: {key}')
            return entry['recs'][:limit]
        else:
            del RECOMMENDATION_CACHE[key]

    if not USE_ML_MODEL or recommendation_model is None or label_encoder is None:
        recs = get_simple_recommendations(
            last_item=payload.get('last_item'),
            time_of_day=payload.get('time_of_day')
        )
        RECOMMENDATION_CACHE[key] = {'time': now, 'recs': recs}
        if len(RECOMMENDATION_CACHE) > CACHE_MAX_SIZE:
            RECOMMENDATION_CACHE.popitem(last=False)
        logger.debug(f'cache set (rule-based): {key}')
        return recs[:limit]

    input_data = {
        'Time_of_Day': payload.get('time_of_day', 'Afternoon'),
        'Day_of_Week': payload.get('day_of_week', 'Mon'),
        'Last_Item': payload.get('last_item', ''),
        'Second_Last_Item': payload.get('second_last_item', ''),
        'Total_Orders': int(payload.get('total_orders', 0))
    }
    df = pd.DataFrame([input_data])
    df['Item_Sequence'] = df['Second_Last_Item'].astype(str) + '_' + df['Last_Item'].astype(str)

    try:
        probs = recommendation_model.predict_proba(df)[0]
        top_idx = np.argsort(probs)[-limit:][::-1]
        recommendations = label_encoder.inverse_transform(top_idx)
        recommendations = [r for r in recommendations if isinstance(r, str) and r]
        recommendations = list(dict.fromkeys(recommendations))[:limit]

        RECOMMENDATION_CACHE[key] = {'time': now, 'recs': recommendations}
        if len(RECOMMENDATION_CACHE) > CACHE_MAX_SIZE:
            RECOMMENDATION_CACHE.popitem(last=False)

        return recommendations
    except Exception as exc:
        print(f'⚠️ ML prediction failed: {exc}')
        recs = get_simple_recommendations(
            last_item=payload.get('last_item'),
            time_of_day=payload.get('time_of_day')
        )
        RECOMMENDATION_CACHE[key] = {'time': now, 'recs': recs}
        if len(RECOMMENDATION_CACHE) > CACHE_MAX_SIZE:
            RECOMMENDATION_CACHE.popitem(last=False)
        return recs[:limit]


load_ml_model()

# Simple recommendation rules as fallback
RECOMMENDATION_RULES = {
    "Cold Coffee": ["iced spanish latte", "iced seasalt latte", "iced caramel macchiato", "iced americano", "matcha latte", "pistachio latte"],
    "Cold Drinks": ["soda pop apple", "soda pop peach", "soda pop grapes", "mango shake"],
    "Meals": ["smoked bacon carbonara", "spaghetti in meatsauce", "beef quesadilla"],
    "Sandwiches": ["fried chicken sandwich", "chori sandwich", "bacon sandwich"],
    "Snacks & Sides": ["french fries", "cheesy shanghai bites", "bacon and cheese poppers", "nachos and cheese"]
}

def get_simple_recommendations(last_item=None, time_of_day=None, limit=3):
    """
    Simple rule-based recommendations (fallback when ML model isn't available)
    """
    recommendations = []
    
    # Rule 1: If they ordered a meal, recommend a drink
    if last_item and last_item.lower() in RECOMMENDATION_RULES["Meals"]:
        recommendations.extend(RECOMMENDATION_RULES["Cold Coffee"][:2])
        recommendations.extend(RECOMMENDATION_RULES["Cold Drinks"][:1])
    
    # Rule 2: If they ordered coffee, recommend a snack
    elif last_item and last_item.lower() in RECOMMENDATION_RULES["Cold Coffee"]:
        recommendations.extend(RECOMMENDATION_RULES["Snacks & Sides"][:2])
        recommendations.extend(RECOMMENDATION_RULES["Sandwiches"][:1])
    
    # Rule 3: Time-based recommendations
    elif time_of_day:
        if time_of_day.lower() == "morning":
            recommendations = ["bacon sandwich", "iced americano", "french fries"]
        elif time_of_day.lower() == "afternoon":
            recommendations = ["iced spanish latte", "beef quesadilla", "nachos and cheese"]
        else:  # evening
            recommendations = ["smoked bacon carbonara", "iced caramel macchiato", "mango shake"]
    
    # Default: popular items
    else:
        recommendations = ["french fries", "iced spanish latte", "nachos and cheese"]
    
    # Ensure we don't recommend the same item they just ordered
    if last_item and last_item.lower() in [r.lower() for r in recommendations]:
        recommendations = [r for r in recommendations if r.lower() != last_item.lower()]
        recommendations.append("pistachio latte")  # add alternative
    
    return recommendations[:limit]


@app.route('/api/health', methods=['GET'])
def health_check():
    """Check if API is running"""
    return jsonify({
        "status": "running",
        "message": "Community Cafe Recommendation API is live!"
    })


@app.route('/api/recommend', methods=['POST'])
def get_recommendations():
    """
    Get product recommendations based on user context
    
    Expected JSON body:
    {
        "user_id": 123,
        "time_of_day": "Morning|Afternoon|Evening",
        "day_of_week": "Mon|Tue|Wed|Thu|Fri|Sat|Sun",
        "last_item": "product name",
        "second_last_item": "product name",
        "total_orders": 10
    }
    """
    try:
        data = request.json or {}
        logger.info(f"/api/recommend request: uid={data.get('user_id')} last_item={data.get('last_item')}")
        start = time.time()
        recommendations = get_ml_recommendations(data)
        elapsed = (time.time() - start) * 1000.0
        method = 'ml_model' if USE_ML_MODEL else 'rule_based'
        logger.info(f"/api/recommend completed in {elapsed:.1f} ms (method={method})")

        return jsonify({
            "success": True,
            "recommendations": recommendations,
            "method": method,
            "user_context": {
                "time_of_day": data.get('time_of_day', 'Afternoon'),
                "day_of_week": data.get('day_of_week'),
                "last_item": data.get('last_item'),
                "second_last_item": data.get('second_last_item'),
                "total_orders": data.get('total_orders')
            }
        })
    except Exception as e:
        logger.exception('Error in /api/recommend')
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


@app.route('/api/recommend/simple', methods=['GET'])
def get_simple_recommendations_api():
    """
    Simple recommendations endpoint - no user context needed
    Returns popular items
    """
    try:
        time_of_day = request.args.get('time', 'Afternoon')
        logger.info(f"/api/recommend/simple request: time={time_of_day}")
        start = time.time()
        recommendations = get_simple_recommendations(time_of_day=time_of_day)
        elapsed = (time.time() - start) * 1000.0
        logger.info(f"/api/recommend/simple completed in {elapsed:.1f} ms")

        return jsonify({
            "success": True,
            "recommendations": recommendations,
            "message": f"Popular items for {time_of_day}"
        })
    except Exception as e:
        logger.exception('Error in /api/recommend/simple')
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


@app.route('/recommend', methods=['GET'])
def recommend_get():
    """
    Compatibility GET endpoint for recommendations.
    Accepts user_id and optional context as query parameters.
    Example: /recommend?user_id=1&time_of_day=Afternoon&day_of_week=Mon&last_item=coffee&second_last_item=sandwich&total_orders=5
    """
    try:
        user_id = request.args.get('user_id')
        time_of_day = request.args.get('time_of_day', 'Afternoon')
        day_of_week = request.args.get('day_of_week', 'Mon')
        last_item = request.args.get('last_item', '')
        second_last_item = request.args.get('second_last_item', '')
        total_orders = int(request.args.get('total_orders', 0))
        
        payload = {
            'user_id': user_id,
            'time_of_day': time_of_day,
            'day_of_week': day_of_week,
            'last_item': last_item,
            'second_last_item': second_last_item,
            'total_orders': total_orders
        }
        logger.info(f"/recommend (GET) request: uid={user_id} last_item={last_item}")
        recommendations = get_ml_recommendations(payload)
        method = 'ml_model' if USE_ML_MODEL else 'rule_based'
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'method': method,
            'user_context': payload
        })
    except Exception as e:
        logger.exception('Error in /recommend (GET)')
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    print("=" * 50)
    print("🍕 Community Bar & Cafe - Recommendation API")
    print("=" * 50)
    print("API is running on: http://localhost:5000")
    print("\nAvailable endpoints:")
    print("  GET  /api/health")
    print("  POST /api/recommend")
    print("  GET  /api/recommend/simple?time=Morning")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
