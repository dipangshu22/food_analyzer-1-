import base64
import os
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

app = FastAPI(
    title="Food Label Analyzer API",
    description="Upload a food label image and get diet analysis based on your profile.",
    version="1.0.0"
)

# Allow all origins (adjust in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Response Schema ───────────────────────────────────────────────────────────
class AnalysisResponse(BaseModel):
    extracted_ingredients: str
    diet_analysis: str


# ─── Helper: Get LLM client ────────────────────────────────────────────────────
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set in environment.")
    return ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        groq_api_key=api_key
    )


# ─── Root ──────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Food Label Analyzer API is running. POST to /analyze to get started."}


# ─── Main Endpoint ─────────────────────────────────────────────────────────────
@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_food_label(
    image: UploadFile = File(..., description="Food label image (JPEG/PNG)"),
    user_info: str = Form(..., description="e.g. I am an 80kg female and I want to lose weight")
):
    # Validate file type
    if image.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="Only JPEG and PNG images are supported.")

    # Read and encode image
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    image_data = base64.b64encode(image_bytes).decode("utf-8")
    mime_type = image.content_type  # e.g. "image/jpeg"

    llm = get_llm()

    # ── Step 1: Extract Ingredients ────────────────────────────────────────────
    try:
        extraction = llm.invoke([
            SystemMessage(content="You are an OCR assistant that extracts food label data accurately."),
            HumanMessage(content=[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_data}"}
                },
                {
                    "type": "text",
                    "text": "Extract all ingredients and their quantities from the ingredients section of this food label."
                }
            ])
        ])
        extracted_data = extraction.content
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ingredient extraction failed: {str(e)}")

    if not extracted_data.strip():
        raise HTTPException(status_code=422, detail="No ingredients could be extracted from the image.")

    # ── Step 2: Diet Analysis ──────────────────────────────────────────────────
    try:
        diet = llm.invoke([
            SystemMessage(content="You are a helpful diet and nutrition assistant."),
            HumanMessage(content=f"""
            Food label data: {extracted_data}
            User profile: {user_info}

            Tell me:
            1. Is this food healthy or unhealthy for my goal?
            2. Key nutrients to watch out for
            3. How much (if any) can I consume per day?
            4. Healthier alternatives,
            provide these points shortly in 80 words
            
            """)
        ])
        diet_analysis = diet.content
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Diet analysis failed: {str(e)}")

    return AnalysisResponse(
        extracted_ingredients=extracted_data,
        diet_analysis=diet_analysis
    )