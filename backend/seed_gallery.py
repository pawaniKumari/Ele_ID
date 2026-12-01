import os
from pathlib import Path
from dotenv import load_dotenv
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from supabase import create_client, Client

BACKEND_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BACKEND_DIR / "images"
load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=True)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
BUCKET_NAME = "elephants_images"

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing SUPABASE_URL or SUPABASE_KEY in backend/.env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
print("[+] Connected to Supabase.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", num_classes=0, pretrained=True)
model.eval().to(DEVICE)

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def compute_embedding(image_path: Path) -> list:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(tensor)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.squeeze(0).cpu().tolist()

gallery_data = [
    {
        "name": "Raja",
        "gender": "Male",
        "age_group": "Mature Adult",
        "distinctive_features": "Large left tusk notch, deep ear depigmentation along lower lobe",
        "bio": "Dominant bull often observed traversing southern lake corridors.",
        "image_file": "raja.jpg"
    },
    {
        "name": "Banu",
        "gender": "Female",
        "age_group": "Adult",
        "distinctive_features": "Straight spine ridge, distinctive V-tear in right ear flap",
        "bio": "Matriarch of the primary riparian herd.",
        "image_file": "banu.jpg"
    }
]

for item in gallery_data:
    img_path = IMAGES_DIR / item["image_file"]

    if not img_path.exists():
        print(f"[!] Skipped {item['name']}: {img_path} not found.")
        continue

    print(f"[*] Processing {item['name']}...")

    with open(img_path, "rb") as f:
        file_bytes = f.read()

    storage_path = f"registry/{item['image_file']}"

    supabase.storage.from_(BUCKET_NAME).upload(
        path=storage_path,
        file=file_bytes,
        file_options={
            "content-type": "image/jpeg",
            "upsert": "true"
        }
    )

    img_url = supabase.storage.from_(BUCKET_NAME).get_public_url(storage_path)

    vector = compute_embedding(img_path)

    supabase.table("elephant_gallery").insert({
        "name": item["name"],
        "gender": item["gender"],
        "age_group": item["age_group"],
        "distinctive_features": item["distinctive_features"],
        "bio": item["bio"],
        "image_url": img_url,
        "embedding": vector
    }).execute()

    print(f"[+] Successfully inserted {item['name']} into elephant_gallery.")