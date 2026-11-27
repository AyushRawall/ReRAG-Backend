from backend.graph.workflow import ask
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.nodes.ingest_node import ingest_node


app = FastAPI(title="ReRAG API")


# ---------------- CORS Configuration ----------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- Basic Endpoints ----------------

@app.get("/")
def home():
    return {"message": "ReRAG Backend is running!"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


# ---------------- PDF Upload Configuration ----------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


# ---------------- PDF Upload Endpoint ----------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Validate filename
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing."
        )

    # Validate file extension
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Generate a unique filename
    safe_filename = Path(file.filename).name

    unique_filename = f"{uuid.uuid4().hex}_{safe_filename}"

    file_path = UPLOAD_DIR / unique_filename

    total_size = 0
    first_chunk = True

    # Save uploaded PDF
    try:

        with open(file_path, "wb") as buffer:

            while True:

                chunk = await file.read(1024 * 1024)  # 1 MB chunks

                if not chunk:
                    break

                total_size += len(chunk)

                # File size validation
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 50 MB limit."
                    )

                # Validate PDF signature
                if first_chunk:

                    if not chunk.startswith(b"%PDF-"):
                        raise HTTPException(
                            status_code=400,
                            detail="Invalid PDF file."
                        )

                    first_chunk = False

                buffer.write(chunk)

    except Exception:

        file_path.unlink(missing_ok=True)
        raise

    finally:

        await file.close()


    # ---------------- Trigger RAG Ingestion ----------------

    ingest_node({
        "pdf_path": str(file_path),
        "question": "",
        "query": "",
        "documents": [],
        "grade": "",
        "attempts": 0,
        "answer": "",
        "sources": []
    })


    # ---------------- Upload Response ----------------

    return {
        "message": "PDF uploaded and processed successfully!",
        "filename": unique_filename,
        "size_bytes": total_size,
        "status": "ingested"
    }
# ---------------- Ask Question Endpoint ----------------

@app.post("/ask")
def ask_question(question: str, filename: str):

    filename = Path(filename).name
    file_path = UPLOAD_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Uploaded PDF not found: {file_path}"
        )

    try:
        result = ask(
            question=question,
            pdf_path=str(file_path)
        )

        return {
            "question": question,
            "answer": result.get("answer", ""),
            "sources": result.get("sources", [])
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )