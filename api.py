import io

from fastapi import FastAPI, File, HTTPException, UploadFile

from predict import predict_image

app = FastAPI(title="Forest, Sea, Building, Street Classifier", version="1.0")


@app.get("/")
def home():
    return {"message": "API is running! Open /docs to upload an image."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        result = predict_image(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image prediction failed: {e}")
    return {"filename": file.filename, **result, "status": "success"}