import fitz  # PyMuPDF
import docx
import hashlib
import os

from utils.logger import get_logger

logger = get_logger("ingestion")

MAX_FILE_SIZE_MB = 5
MIN_TEXT_LENGTH = 50  # below this = likely image-only PDF


def compute_file_hash(file_path: str) -> str:
    """
    Returns the SHA-256 hex digest of the file's raw bytes.
    Used as a stable cache key — same content always produces the same hash
    regardless of filename or upload time.
    """
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_document(file_path: str) -> dict:
    """
    Loads a PDF or DOCX file and returns extracted text + metadata.
    Raises guardrail errors for invalid inputs.
    """
    # GUARDRAIL 1: File must exist
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # GUARDRAIL 2: File size check (prevents huge file abuse)
    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File too large ({size_mb:.1f}MB). Max allowed: {MAX_FILE_SIZE_MB}MB")

    ext = os.path.splitext(file_path)[-1].lower()
    file_name = os.path.basename(file_path)

    # GUARDRAIL 3: Only PDF or DOCX allowed
    if ext not in [".pdf", ".docx"]:
        raise ValueError(f"Unsupported format: {ext}. Upload PDF or DOCX only.")

    if ext == ".pdf":
        doc = fitz.open(file_path)
        content = "\n".join(page.get_text() for page in doc)
    else:
        doc = docx.Document(file_path)
        content = "\n".join(para.text for para in doc.paragraphs)

    # GUARDRAIL 4: Image-only PDF detection
    if len(content.strip()) < MIN_TEXT_LENGTH:
        raise ValueError(
            f"Could not extract text from '{file_name}'. "
            "This may be a scanned/image-only PDF. Please upload a text-based PDF."
        )

    return {
        "file_name": file_name,
        "file_type": ext,
        "file_hash": compute_file_hash(file_path),
        "content": content.strip()
    }


def load_multiple_documents(file_paths: list) -> dict:
    """
    Loads multiple resumes with graceful degradation.
    Failed files are tracked separately — one failure never blocks others.
    """
    successful = []
    failed = []

    for path in file_paths:
        try:
            result = load_document(path)
            successful.append(result)
        except Exception as e:
            logger.warning("Failed to load '%s': %s", os.path.basename(path), str(e))
            failed.append({"file_name": os.path.basename(path), "error": str(e)})

    return {"successful": successful, "failed": failed}
