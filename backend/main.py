import joblib
import pandas as pd
import numpy as np
import os
import boto3
import time
from typing import List, Dict, Any, Union, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, Integer, String, Float, DateTime
from datetime import datetime

app = FastAPI(
    title="MediScan Africa API",
    description="Plateforme Intelligente de Détection de Maladies (MediScan)",
    version="1.0.0"
)

# ─── Configuration AWS & DB ───────────────────────────────────────────────────
# Ces variables seraient injectées via Terraform (Environment variables)
RDS_URL = os.getenv("RDS_URL", "mysql+aiomysql://admin:MedIScan2026!@localhost/mediscan")
DYNAMODB_TABLE = os.getenv("DYNAMODB_TABLE", "mediscan-africa-cache")

# Configuration SQLAlchemy (Mocké si non dispo)
try:
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    engine = create_async_engine(RDS_URL, echo=True)
    async_session = sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
except Exception as e:
    print(f"⚠️ RDS non configuré : {e}")
    engine = None

# Configuration DynamoDB
try:
    dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
    cache_table = dynamodb.Table(DYNAMODB_TABLE)
except Exception as e:
    print(f"⚠️ DynamoDB non configuré : {e}")
    cache_table = None

# ─── Configuration des Chemins ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Chemins des modèles et scalers
CANCER_MODEL_PATH = os.path.join(MODELS_DIR, "breast_cancer_best_model.joblib")
CANCER_SCALER_PATH = os.path.join(MODELS_DIR, "breast_cancer_scaler.joblib")

HEART_MODEL_PATH = os.path.join(MODELS_DIR, "heart_disease_best_model.joblib")
HEART_SCALER_PATH = os.path.join(MODELS_DIR, "heart_disease_scaler.joblib")

# ─── Chargement des Modèles au Démarrage ──────────────────────────────────────
models = {}

@app.on_event("startup")
def load_models():
    try:
        models["cancer"] = joblib.load(CANCER_MODEL_PATH)
        models["cancer_scaler"] = joblib.load(CANCER_SCALER_PATH)
        models["heart"] = joblib.load(HEART_MODEL_PATH)
        models["heart_scaler"] = joblib.load(HEART_SCALER_PATH)
        print("✅ Modèles chargés avec succès.")
    except Exception as e:
        print(f"❌ Erreur lors du chargement des modèles : {e}")

# ─── Schémas Pydantic ─────────────────────────────────────────────────────────

class CancerInput(BaseModel):
    # Les 30 features du dataset Wisconsin
    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concave_points_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concave_points_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concave_points_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float

class HeartInput(BaseModel):
    # Les 13 features du dataset Cleveland
    age: int
    sex: int  # 1=M, 0=F
    cp: int   # 0-3
    trestbps: float
    chol: float
    fbs: int  # 0 or 1
    restecg: int # 0-2
    thalch: float
    exang: int # 0 or 1
    oldpeak: float
    slope: int # 0-2
    ca: float
    thal: int # 0-2

# ─── Schémas & Utilitaires ───────────────────────────────────────────────────

class PatientData(BaseModel):
    patient_uuid: str
    region: Optional[str] = "Dakar"

class CancerInput(CancerInput): # Héritage ou extension si nécessaire
    patient: Optional[PatientData] = None

class HeartInput(HeartInput):
    patient: Optional[PatientData] = None

# Fonctions de Persistance
async def log_to_rds(pathology: str, result: Dict[str, Any], patient_uuid: str):
    if not engine: return
    async with async_session() as session:
        async with session.begin():
            # Logique d'insertion simplifiée (SQL direct pour le lab)
            query = text("""
                INSERT INTO diagnostics (pathology, prediction, probability, severity, recommendations, patient_id)
                VALUES (:path, :pred, :prob, :sev, :rec, 1) -- Patient 1 par défaut pour le test
            """)
            await session.execute(query, {
                "path": pathology, "pred": result["prediction"], 
                "prob": result["probability"], "sev": result["severity"],
                "rec": str(result["recommendations"])
            })

def get_from_cache(payload_hash: str):
    if not cache_table: return None
    try:
        response = cache_table.get_item(Key={'pk': payload_hash})
        return response.get('Item')
    except: return None

def set_to_cache(payload_hash: str, result: Dict[str, Any]):
    if not cache_table: return
    try:
        result['pk'] = payload_hash
        result['ttl'] = int(time.time() + 3600) # Cache 1 heure
        cache_table.put_item(Item=result)
    except: pass

# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def read_root():
    return {
        "message": "Bienvenue sur l'API MediScan Africa",
        "status": "online",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    loaded = all(k in models for k in ["cancer", "heart"])
    return {"status": "healthy" if loaded else "degraded", "models_loaded": loaded}

@app.post("/diagnostic/cancer", response_model=DiagnosticResponse)
async def predict_cancer(data: CancerInput):
    if "cancer" not in models:
        raise HTTPException(status_code=500, detail="Modèle Cancer non chargé")
    
    # Générer un hash pour le cache (basé sur les features)
    feature_keys = [k for k in data.dict().keys() if k != 'patient']
    payload_str = str([data.dict()[k] for k in feature_keys])
    payload_hash = f"cancer_{hash(payload_str)}"

    # 1. Vérifier le cache DynamoDB
    cached = get_from_cache(payload_hash)
    if cached:
        print("💡 Cache hit (DynamoDB)")
        return cached

    # 2. Préparation et Prédiction
    input_data = pd.DataFrame([ {k: v for k, v in data.dict().items() if k != 'patient'} ])
    input_data.columns = [c.replace('_', ' ') if 'concave' in c else c for c in input_data.columns]
    
    try:
        scaled_data = models["cancer_scaler"].transform(input_data)
        proba = models["cancer"].predict_proba(scaled_data)[0][1]
        prediction = int(models["cancer"].predict(scaled_data)[0])
        
        res_label = "MALIGNANT (CANCER)" if prediction == 1 else "BENIGN"
        severity = "HIGH" if proba > 0.7 else ("MEDIUM" if proba > 0.4 else "LOW")
        recommends = ["Consultation oncologique requise." if prediction == 1 else "Surveillance annuelle."]
        
        result = {
            "pathology": "Breast Cancer",
            "prediction": res_label,
            "probability": round(float(proba), 4),
            "severity": severity,
            "recommendations": recommends
        }

        # 3. Sauvegarder dans RDS & DynamoDB Cache
        await log_to_rds("Cancer", result, data.patient.patient_uuid if data.patient else "anonymous")
        set_to_cache(payload_hash, result)

        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {str(e)}")

@app.post("/diagnostic/heart", response_model=DiagnosticResponse)
async def predict_heart(data: HeartInput):
    if "heart" not in models:
        raise HTTPException(status_code=500, detail="Modèle Cardio non chargé")
    
    # 1. Cache Check
    feature_keys = [k for k in data.dict().keys() if k != 'patient']
    payload_str = str([data.dict()[k] for k in feature_keys])
    payload_hash = f"heart_{hash(payload_str)}"
    
    cached = get_from_cache(payload_hash)
    if cached:
        print("💡 Cache hit (DynamoDB)")
        return cached

    # 2. Prédiction
    input_data = pd.DataFrame([ {k: v for k, v in data.dict().items() if k != 'patient'} ])
    
    try:
        scaled_data = models["heart_scaler"].transform(input_data)
        proba = models["heart"].predict_proba(scaled_data)[0][1]
        prediction = int(models["heart"].predict(scaled_data)[0])
        
        res_label = "MALADIE CARDIOVASCULAIRE DÉTECTÉE" if prediction == 1 else "SAIN"
        severity = "CRITICAL" if proba > 0.8 else ("MODERATE" if proba > 0.5 else "LOW")
        recommends = ["Consultation cardiologique immédiate." if prediction == 1 else "Maintenir une activité physique."]
        
        result = {
            "pathology": "Cardiovascular Disease",
            "prediction": res_label,
            "probability": round(float(proba), 4),
            "severity": severity,
            "recommendations": recommends
        }

        # 3. Log & Cache
        await log_to_rds("Heart", result, data.patient.patient_uuid if data.patient else "anonymous")
        set_to_cache(payload_hash, result)

        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {str(e)}")

# Démarrage direct via python possible (pour debug local)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
