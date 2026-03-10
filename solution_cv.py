import cv2
import numpy as np
import sys
import os
from pdf2image import convert_from_path
from PIL import Image

def load_image(file_path):
    """
    Loads an image from file_path. If the file is a PDF, converts the first page to an image.
    """
    if file_path.lower().endswith('.pdf'):
        print(f"Converting PDF {file_path} to image...")
        pages = convert_from_path(file_path, first_page=1, last_page=1)
        if not pages:
            return None
        # Convert PIL image to OpenCV format (BGR)
        img_rgb = np.array(pages[0])
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    else:
        return cv2.imread(file_path)

def process_file(file_path, output_base_dir):
    """
    Processes a single file and categorizes it into signed/unsigned/to_verify.
    """
    filename = os.path.basename(file_path)
    
    print(f"\n--- Processing: {filename} ---")
    img = load_image(file_path)
    if img is None:
        print(f"Error: Could not read or convert {file_path}")
        return

    # 2. Preprocessing
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Remove Horizontal and Vertical Lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    detected_h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    detected_v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    lines = cv2.add(detected_h_lines, detected_v_lines)
    no_lines = cv2.subtract(binary, lines)

    # 4. Connect component parts
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 5))
    dilated = cv2.dilate(no_lines, kernel, iterations=1)

    # 5. Find Contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_count = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h) if h > 0 else 0

        if area < 500 or aspect_ratio > 10 or h < 20: 
            continue

        detected_count += 1
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(img, 'Signature?', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Categorization logic based on detected signature candidates
    if detected_count == 0:
        category = "unsigned"
    elif detected_count >= 2:
        category = "signed"
    else:
        category = "to_verify"

    category_dir = os.path.join(output_base_dir, category)
    os.makedirs(category_dir, exist_ok=True)
    
    output_path = os.path.join(category_dir, f"detected_{os.path.splitext(filename)[0]}.jpg")
    cv2.imwrite(output_path, img)
    
    print(f"Finished {filename}. Category: {category.upper()} (Detected candidates: {detected_count})")
    print(f"Output saved to: {output_path}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python solution_cv.py <input_path> [output_dir]")
        return

    input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    else:
        output_dir = os.path.join(os.path.dirname(input_path) if os.path.isfile(input_path) else input_path, "output_cv")
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory set to: {os.path.abspath(output_dir)}")

    supported_ext = ('.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    files_to_process = []
    
    if os.path.isfile(input_path):
        files_to_process.append(input_path)
    elif os.path.isdir(input_path):
        for f in os.listdir(input_path):
            full_path = os.path.join(input_path, f)
            if os.path.isfile(full_path) and f.lower().endswith(supported_ext):
                files_to_process.append(full_path)
        
        if not files_to_process:
            print(f"Debug: Directory {input_path} contains: {os.listdir(input_path)}")
    else:
        print(f"Error: {input_path} is not a valid file or directory.")
        return

    print(f"Found {len(files_to_process)} files to process.")

    for file in files_to_process:
        try:
            process_file(file, output_dir)
        except Exception as e:
            print(f"Failed to process {file}: {e}")

if __name__ == "__main__":
    main()
