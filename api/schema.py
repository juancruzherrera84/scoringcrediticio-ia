from pydantic import BaseModel, Field

class ScoringInput(BaseModel):
    """
    Datos de entrada para el scoring crediticio.
    """
    Edad: float = Field(..., ge=18, le=99, description="Edad del solicitante (18 a 99 años)")
    IngresosMensuales: float = Field(..., ge=0, description="Ingreso mensual declarado")
    AntiguedadLaboralMeses: float = Field(..., ge=0, description="Antigüedad laboral en meses")
    MontoSolicitado: float = Field(..., ge=1, description="Monto del préstamo solicitado")
    PlazoMeses: float = Field(..., ge=1, description="Plazo en meses del préstamo")
    RelCuotaIngreso: float = Field(..., ge=0, description="Relación cuota/ingreso calculada")
    EstadoCivil: str = Field("Soltero", description="Estado civil del solicitante")
    TienePropiedad: int = Field(0, description="Indica si posee propiedad (1 = Sí, 0 = No)")
    TieneGarantia: int = Field(0, description="Indica si presenta garantía (1 = Sí, 0 = No)")
    SituacionVeraz: int = Field(0, description="Situación crediticia en Veraz (0 = sin deudas, mayor = peor)")
    Destino: str = Field("Consumo", description="Destino del crédito")

class ScoringOutput(BaseModel):
    """
    Respuesta que devuelve el modelo de scoring.
    """
    version: str
    input: ScoringInput
    score: float = Field(..., ge=0, le=1, description="Probabilidad de aprobación (0 a 1)")
    decision: str = Field(..., description="Resultado de la evaluación: APROBADO o RECHAZADO")
