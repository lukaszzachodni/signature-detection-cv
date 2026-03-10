# Signature & Stamp Detection (Pure CV Solution)

This solution uses **Computer Vision (OpenCV)** morphological operations to detect signature-like blobs in images and PDFs.

## Prerequisites
- Docker & Docker Compose

## Installation & Running

### 1. Build the Docker image
```bash
docker build -t signature-cv .
```

### 2. Run Interactively (Recommended)
This mode allows you to stay inside the container and run the script manually on different files.

```bash
# 1. Start the container in the background
docker-compose up -d

# 2. Enter the container
docker exec -it signature-cv-dev bash

# 3. Inside the container, run the detection on all files in /data:
python solution_cv.py /data /app/output
```

### 3. Quick Run (One-off command)
If you just want to process everything and exit:
```bash
docker-compose run --rm signature-cv python solution_cv.py /data /app/output
```

## Output Structure
Results are saved in the `output/` directory, categorized into:
- `signed/`: 2 or more candidate blobs detected (likely signature + stamp).
- `unsigned/`: No candidate blobs found.
- `to_verify/`: Exactly 1 candidate blob found (needs manual check).

## Why CV?
- **Speed:** Extremely fast and lightweight.
- **No Training Needed:** Works based on mathematical heuristics.
- **Privacy:** All processing is local, no models to download.

## Limitations
- Sensitive to noise and complex document structures.
- May pick up handwriting or printed text as "signature candidates".
