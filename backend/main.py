import io
import os
import time
import asyncio
from pathlib import Path
from typing import Tuple, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageOps
import timm
import torch
import torchvision.transforms as T
from ultralytics import YOLO
from supabase import create_client, Client

# Load .env configuration
BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=True)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
ADMIN_KEY = os.getenv("ADMIN_KEY", "safari-admin-2026")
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

# Request schemas for tourist sighting submissions & admin moderation
class SightingSubmission(BaseModel):
    inference_id: str
    suggested_name: Optional[str] = "Unnamed Individual"
    gender: Optional[str] = "Unknown"
    age_group: Optional[str] = "Unknown"
    distinctive_features: str
    location_notes: Optional[str] = ""

class AdminApprovalRequest(BaseModel):
    approved_name: str
    gender: str = "Unknown"
    age_group: str = "Unknown"
    distinctive_features: str = ""
    bio: str = ""
    merge_with_existing_name: Optional[str] = None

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

    # Step 4: Persist Query Image & Save Telemetry (including embedding) to 'elephants_images' bucket
    unique_filename = f"queries/{int(time.time())}_{file.filename}"
    supabase.storage.from_(BUCKET_NAME).upload(
        path=unique_filename,
        file=image_bytes,
        file_options={"content-type": file.content_type}
    )
    query_image_public_url = supabase.storage.from_(BUCKET_NAME).get_public_url(unique_filename)

    log_res = supabase.table("tourist_inferences").insert({
        "query_image_url": query_image_public_url,
        "matched_elephant_id": matched_profile["id"] if matched_profile else None,
        "similarity_score": similarity,
        "latency_ms": latency_ms,
        "embedding": query_vector
    }).execute()

    inference_id = log_res.data[0]["id"] if log_res.data else None

    return {
        "identified": matched_profile is not None,
        "inference_id": inference_id,
        "similarity_score": round(similarity, 4),
        "latency_ms": latency_ms,
        "query_image_url": query_image_public_url,
        "elephant_data": matched_profile if matched_profile else {
            "name": "Unregistered / Unknown Elephant",
            "bio": "We couldn't confidently match this elephant to the current registry yet. This may be a new individual or one that needs more reference photos. You can share sighting details below to help the team review and protect this elephant.",
            "distinctive_features": "Not cataloged",
            "gender": "Unknown",
            "age_group": "Unknown",
            "all_images": []
        }
    }

# Tourist submits details for an unrecognized elephant
@app.post("/api/v1/sightings")
async def submit_unrecognized_sighting(payload: SightingSubmission):
    inf_res = (
        supabase.table("tourist_inferences")
        .select("query_image_url, embedding")
        .eq("id", payload.inference_id)
        .single()
        .execute()
    )
    if not inf_res.data:
        raise HTTPException(status_code=404, detail="Scan session not found.")

    supabase.table("pending_sightings").insert({
        "image_url": inf_res.data["query_image_url"],
        "embedding": inf_res.data["embedding"],
        "suggested_name": payload.suggested_name or "Unnamed Individual",
        "gender": payload.gender,
        "age_group": payload.age_group,
        "distinctive_features": payload.distinctive_features,
        "location_notes": payload.location_notes,
        "status": "pending"
    }).execute()

    return {"status": "submitted", "message": "Thank you! Your sighting has been sent to park admins for verification."}

# Park admin moderation endpoints
def verify_admin(x_admin_key: str):
    if x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Invalid admin key.")

@app.get("/api/v1/admin/pending")
async def list_pending_sightings(x_admin_key: str = Header(...)):
    verify_admin(x_admin_key)
    res = (
        supabase.table("pending_sightings")
        .select("id, created_at, image_url, suggested_name, gender, age_group, distinctive_features, location_notes, status")
        .eq("status", "pending")
        .order("created_at", desc=True)
        .execute()
    )
    return {"pending": res.data}

@app.post("/api/v1/admin/approve/{sighting_id}")
async def approve_sighting(sighting_id: str, approval: AdminApprovalRequest, x_admin_key: str = Header(...)):
    verify_admin(x_admin_key)

    sighting_res = (
        supabase.table("pending_sightings")
        .select("*")
        .eq("id", sighting_id)
        .single()
        .execute()
    )
    if not sighting_res.data:
        raise HTTPException(status_code=404, detail="Pending sighting not found.")

    sighting = sighting_res.data

    if approval.merge_with_existing_name:
        existing_res = (
            supabase.table("elephant_gallery")
            .select("name, gender, age_group, distinctive_features, bio")
            .eq("name", approval.merge_with_existing_name)
            .limit(1)
            .execute()
        )
        if not existing_res.data:
            raise HTTPException(status_code=404, detail=f"No existing elephant named '{approval.merge_with_existing_name}'.")

        base = existing_res.data[0]
        supabase.table("elephant_gallery").insert({
            "name": base["name"],
            "gender": base["gender"],
            "age_group": base["age_group"],
            "distinctive_features": base["distinctive_features"],
            "bio": base["bio"],
            "image_url": sighting["image_url"],
            "embedding": sighting["embedding"]
        }).execute()
    else:
        supabase.table("elephant_gallery").insert({
            "name": approval.approved_name,
            "gender": approval.gender,
            "age_group": approval.age_group,
            "distinctive_features": approval.distinctive_features or sighting["distinctive_features"],
            "bio": approval.bio or f"Cataloged from visitor sighting ({sighting.get('location_notes', '')}).",
            "image_url": sighting["image_url"],
            "embedding": sighting["embedding"]
        }).execute()

    supabase.table("pending_sightings").update({"status": "approved"}).eq("id", sighting_id).execute()
    return {"status": "approved", "elephant_name": approval.merge_with_existing_name or approval.approved_name}

@app.post("/api/v1/admin/reject/{sighting_id}")
async def reject_sighting(sighting_id: str, x_admin_key: str = Header(...)):
    verify_admin(x_admin_key)
    supabase.table("pending_sightings").update({"status": "rejected"}).eq("id", sighting_id).execute()
    return {"status": "rejected"}

# Serve Mobile Web Frontend
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
BACKEND_IMAGES_DIR = BACKEND_DIR / "images"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")

if BACKEND_IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(BACKEND_IMAGES_DIR)), name="images")