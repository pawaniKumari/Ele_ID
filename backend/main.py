import io
import os
import time
import asyncio
from pathlib import Path
from typing import Tuple, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
import timm
import torch
import torchvision.transforms as T
from ultralytics import YOLO
from supabase import create_client, Client
from PIL import Image, ImageOps

# Load .env configuration
BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=True)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
BUCKET_NAME = "elephants_images"

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI(title="Elephant Re-ID Safari Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Object Detector (YOLOv8 default; class 20 in COCO is elephant)
yolo_detector = YOLO("yolov8n.pt")

# 2. MegaDescriptor Re-ID Extractor (WildlifeDatasets official public checkpoint)
reid_extractor = timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", num_classes=0, pretrained=True)
reid_extractor.eval().to(DEVICE)

reid_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Detects and crops the primary elephant bounding box
def extract_elephant_crop(image: Image.Image) -> Image.Image:
    results = yolo_detector(image, verbose=False)
    for result in results:
        for box in result.boxes:
            if int(box.cls[0].item()) == 20:  # Elephant class
                coords = box.xyxy[0].cpu().numpy().astype(int)
                w, h = image.size
                pad = 10
                x1, y1 = max(0, coords[0] - pad), max(0, coords[1] - pad)
                x2, y2 = min(w, coords[2] + pad), min(h, coords[3] + pad)
                return image.crop((x1, y1, x2, y2))
    return image

# Generates normalized 768-d feature vector representation
def extract_megadescriptor_embedding(cropped_img: Image.Image) -> list:
    tensor = reid_transform(cropped_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        features = reid_extractor(tensor)
        normalized_features = torch.nn.functional.normalize(features, p=2, dim=1)
    return normalized_features.squeeze(0).cpu().tolist()

# Queries Supabase pgvector using cosine similarity
def match_vector_in_database(embedding: list, threshold: float = 0.60) -> Tuple[Optional[dict], float]:
    rpc_res = supabase.rpc(
        "match_elephants",
        {
            "query_embedding": embedding,
            "match_threshold": threshold,
            "match_count": 1
        }
    ).execute()

    if rpc_res.data and len(rpc_res.data) > 0:
        match = rpc_res.data[0]
        return match, float(match["similarity"])
    return None, 0.0

@app.post("/api/v1/identify")
async def identify_elephant_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    start_timer = time.perf_counter()
    image_bytes = await file.read()
    raw_pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Step 1: Automated Detection & Cropping
    cropped_image = await asyncio.to_thread(extract_elephant_crop, raw_pil_image)

    # Step 2: MegaDescriptor Feature Vector Extraction (Original + Mirrored View)
    mirrored_image = ImageOps.mirror(cropped_image)
    query_vector, flipped_vector = await asyncio.gather(
        asyncio.to_thread(extract_megadescriptor_embedding, cropped_image),
        asyncio.to_thread(extract_megadescriptor_embedding, mirrored_image),
    )

    # Step 3: pgvector Cosine Match (Evaluate both orientations concurrently)
    (match_orig, sim_orig), (match_flip, sim_flip) = await asyncio.gather(
        asyncio.to_thread(match_vector_in_database, query_vector),
        asyncio.to_thread(match_vector_in_database, flipped_vector),
    )

    # Select the orientation yielding the highest similarity score
    if sim_orig >= sim_flip:
        matched_profile, similarity = match_orig, sim_orig
    else:
        matched_profile, similarity = match_flip, sim_flip

    latency_ms = round((time.perf_counter() - start_timer) * 1000, 2)

    # Step 4: Persist Query Image & Save Telemetry to 'elephants_images' bucket
    unique_filename = f"queries/{int(time.time())}_{file.filename}"
    supabase.storage.from_(BUCKET_NAME).upload(
        path=unique_filename,
        file=image_bytes,
        file_options={"content-type": file.content_type}
    )
    query_image_public_url = supabase.storage.from_(BUCKET_NAME).get_public_url(unique_filename)

    supabase.table("tourist_inferences").insert({
        "query_image_url": query_image_public_url,
        "matched_elephant_id": matched_profile["id"] if matched_profile else None,
        "similarity_score": similarity,
        "latency_ms": latency_ms
    }).execute()

    return {
        "identified": matched_profile is not None,
        "similarity_score": round(similarity, 4),
        "latency_ms": latency_ms,
        "query_image_url": query_image_public_url,
        "elephant_data": matched_profile if matched_profile else {
            "name": "Unregistered / Unknown Elephant",
            "bio": "The observed animal does not exceed the similarity confidence threshold for known registry individuals.",
            "distinctive_features": "Not cataloged",
            "gender": "Unknown",
            "age_group": "Unknown"
        }
    }

# Serve Mobile Web Frontend
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")