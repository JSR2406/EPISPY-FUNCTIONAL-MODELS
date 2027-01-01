"""Local synthetic research API. No clinical request or inference endpoint."""
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from research import evaluate
from check_models import inventory

app=FastAPI(title="EpiSpy synthetic research contract",version="3.0",
            description="Fixed synthetic structural checks only; no clinical predictions.")

@app.get("/")
@app.get("/health")
def health():
    return JSONResponse({"status":"research_only","synthetic_only":True,
                         "models_loaded":False,"prediction_enabled":False,
                         "provider_enabled":False,"clinical_validation":False},
                        headers={"Cache-Control":"no-store"})

@app.get("/research/eval")
def research_eval():
    return JSONResponse(evaluate(),headers={"Cache-Control":"no-store"})

@app.get("/research/artifacts")
def research_artifacts():
    # Recorded repository metadata only, not a read of actual model/data bytes.
    return JSONResponse(inventory(),headers={"Cache-Control":"no-store"})

@app.post("/predict")
@app.post("/predict/simple")
def disabled_prediction():
    # No Request, body model, health parameters, provider or exception echo.
    return JSONResponse({"error":"clinical_prediction_disabled","prediction_enabled":False},
                        status_code=410,headers={"Cache-Control":"no-store"})

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8000,access_log=False)
