from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
import shutil
import subprocess
import uuid
import os

app = FastAPI()

@app.get("/")
def home():
    return {"status": "API is running"}

@app.post("/try-on")
async def try_on(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    category: str = Form("tops")
):
    job_id = str(uuid.uuid4())

    person_path = f"/content/person_{job_id}.jpeg"
    garment_path = f"/content/garment_{job_id}.jpeg"

    output_dir = f"/content/fashn-vton-1.5/api_output_{job_id}"

    with open(person_path, "wb") as f:
        shutil.copyfileobj(person_image.file, f)

    with open(garment_path, "wb") as f:
        shutil.copyfileobj(garment_image.file, f)

    cmd = [
        "python",
        "examples/basic_inference.py",
        "--weights-dir", "weights",
        "--person-image", person_path,
        "--garment-image", garment_path,
        "--category", category,
        "--num-timesteps", "50",
        "--guidance-scale", "3",
        "--output-dir", output_dir
    ]

    subprocess.run(
        cmd,
        cwd="/content/fashn-vton-1.5",
        check=True
    )

    result_path = f"{output_dir}/output_00.png"

    return FileResponse(
        result_path,
        media_type="image/png"
    )
