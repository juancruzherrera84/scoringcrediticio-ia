from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from typing import List
import joblib
import numpy as np

try:
    # si se corre como modulo uvicorn api.main:app
    from .schema import ScoringInput, ScoringOutput
except ImportError:
    # fallback si se corre desde la carpeta api con python main.py 
    from schema import ScoringInput, ScoringOutput

# ----------------------------------
# Config general
# ----------------------------------
app = FastAPI(title="Scoring Crediticio IA", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_VERSION = "v0.1"
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "scoring_model.pkl"

# Enumeraciones
ESTADOS_CIVILES = ["Soltero", "Casado", "Divorciado", "Viudo", "UnionLibre"]
DESTINOS = ["Consumo", "Refinanciacion", "Hipotecario", "Automotor", "Inversion"]

# Orden esperado de features para el modelo entrenado
# Numéricos "crudos":
NUMERIC_FEATURES = [
    "Edad",
    "IngresosMensuales",
    "AntiguedadLaboralMeses",
    "MontoSolicitado",
    "PlazoMeses",
    "RelCuotaIngreso",
    "TienePropiedad",
    "TieneGarantia",
    "SituacionVeraz",
]

ONEHOT_ESTADO = [f"EstadoCivil_{e}" for e in ESTADOS_CIVILES]
ONEHOT_DESTINO = [f"Destino_{d}" for d in DESTINOS]

EXPECTED_FEATURES: List[str] = NUMERIC_FEATURES + ONEHOT_ESTADO + ONEHOT_DESTINO

# ----------------------------------
# Carga del modelo
# ----------------------------------
model = None
model_feature_count = None
if MODEL_PATH.exists():
    try:
        model = joblib.load(MODEL_PATH)
        # algunos estimadores de sklearn tienen n_features_in_
        model_feature_count = getattr(model, "n_features_in_", None)
        print(f"[INFO] Modelo cargado: {MODEL_PATH.name} (features esperadas por el modelo: {model_feature_count})")
    except Exception as e:
        print(f"[WARN] No se pudo cargar el modelo ({MODEL_PATH}): {e}")


# ----------------------------------
# Helpers
# ----------------------------------
def _one_hot(value: str, choices: List[str]) -> List[int]:
    """Devuelve un vector one-hot para 'value' dentro de 'choices' (case-insensitive)."""
    v = (value or "").strip().lower()
    return [1 if v == c.lower() else 0 for c in choices]

def _vectorize(inp: ScoringInput) -> np.ndarray:
    """
    Transforma el ScoringInput en el vector de features en el orden EXPECTED_FEATURES.
    Si agregás/quitas categorías, actualizá ESTADOS_CIVILES/DESTINOS arriba.
    """
    # Numéricos
    base = [
        float(inp.Edad),
        float(inp.IngresosMensuales),
        float(inp.AntiguedadLaboralMeses),
        float(inp.MontoSolicitado),
        float(inp.PlazoMeses),
        float(inp.RelCuotaIngreso),
        int(inp.TienePropiedad),
        int(inp.TieneGarantia),
        int(inp.SituacionVeraz),
    ]
    # Categorica
    oh_estado = _one_hot(inp.EstadoCivil, ESTADOS_CIVILES)
    oh_destino = _one_hot(inp.Destino, DESTINOS)
    vec = np.array(base + oh_estado + oh_destino, dtype=float)
    return vec.reshape(1, -1)

def _heuristic_score(inp: ScoringInput) -> float:    
    # Normalizaciones básicas para llevar a [0,1] términos relevantes
    edad_norm = (min(max(inp.Edad, 18), 99) - 18) / (99 - 18)  # 18..99
    ingreso_norm = min(max(inp.IngresosMensuales, 0), 1_000_000) / 1_000_000  # cap en 1M
    antig_norm = min(max(inp.AntiguedadLaborMeses, 0), 360) / 360  # cap en 30 años
    # Penalización por relación cuota/ingreso (cuanto más alta peor)
    rci = min(max(inp.RelCuotaIngreso, 0), 2.0)  # cap 200% por robustez
    rci_penalty = 1.0 - min(rci / 0.6, 1.0)      # 0 si rci>=0.6, 1 si rci=0

    # Bonos / penalizaciones discretos
    tiene_prop = 0.07 if int(inp.TienePropiedad) == 1 else 0.0
    tiene_gar = 0.05 if int(inp.TieneGarantia) == 1 else 0.0

    # Situación Veraz: 0 mejor; 1..5 peor 
    veraz = int(inp.SituacionVeraz)
    veraz_penalty = min(max(veraz, 0), 5) * 0.05  # hasta -0.25

    # Estado civil
    estado_bonus = 0.03 if (inp.EstadoCivil or "").lower() in ("casado", "unionlibre") else 0.0

    # Destino 
    destino_bonus = 0.03 if (inp.Destino or "").lower() in ("hipotecario", "inversion") else 0.0

    raw = (
        0.25 * edad_norm
        + 0.35 * ingreso_norm
        + 0.20 * antig_norm
        + 0.20 * rci_penalty
        + tiene_prop
        + tiene_gar
        + estado_bonus
        + destino_bonus
        - veraz_penalty
    )

    # clamp 0..1
    return float(min(max(raw, 0.0), 1.0))


# ----------------------------------
# Endpoints
# ----------------------------------
@app.get("/")
def root():
    return {
        "ok": True,
        "api": "Scoring Crediticio IA",
        "version": MODEL_VERSION,
        "modelo_cargado": model is not None,
        "modelo_espera_n_features": model_feature_count,
        "feature_vector_definido": len(EXPECTED_FEATURES),
    }

@app.get("/model/info")
def model_info():
    return {
        "version": MODEL_VERSION,
        "modelo_cargado": model is not None,
        "n_features_modelo": model_feature_count,
        "features_definidas": EXPECTED_FEATURES,
        "categorias": {
            "EstadoCivil": ESTADOS_CIVILES,
            "Destino": DESTINOS,
        },
        "ruta_modelo": str(MODEL_PATH),
    }

@app.post("/predict", response_model=ScoringOutput)
def predict(input: ScoringInput):
    # Vectorizar entrada
    x = _vectorize(input)

    use_model = (
        model is not None
        and model_feature_count is not None
        and int(model_feature_count) == x.shape[1]
    )

    if use_model:
        try:
            proba = model.predict_proba(x)[0][1]
            score = float(proba)
        except Exception as e:
            # fallback si el modelo falla al predecir
            print(f"[WARN] Falla en predict_proba, usando heurística: {e}")
            score = _heuristic_score(input)
    else:
        # si no hay modelo o la cantidad de features no coincide, usar heurística
        if model is not None and model_feature_count is not None and model_feature_count != x.shape[1]:
            print(f"[WARN] Mismatch de features: modelo={model_feature_count}, entrada={x.shape[1]}. Usando heurística.")
        score = _heuristic_score(input)

    decision = "APROBADO" if score >= 0.5 else "RECHAZADO"

    return ScoringOutput(
        version=MODEL_VERSION,
        input=input,
        score=score,
        decision=decision,
    )
