import cv2
import numpy as np
import os

# Specify the folder path containing all test images
img_dir = "stain_Test"  
defect_dir = "defect_results"
results_dir = "final_results"

# Create output directories
os.makedirs(defect_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

def detect_stain(img):
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Calculate Texture Gradient (Sobel)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobelx, sobely)
    magnitude = cv2.convertScaleAbs(magnitude)

    # 3. Inverse Thresholding (Threshold set to 40)
    _, binary = cv2.threshold(magnitude, 40, 255, cv2.THRESH_BINARY_INV)

    # 4. Morphological Cleaning
    # Step 1: Use Open to completely remove tiny white noise dots
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph_open = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Step 2: Use Close to fill in any small black holes inside the stain
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    morph_close = cv2.morphologyEx(morph_open, cv2.MORPH_CLOSE, kernel_close)

    # 5. Contour Detection and Filtering
    contours, _ = cv2.findContours(morph_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Stains are solid blocks of a certain area; filter out remaining noise
        if area > 400: 
            x, y, w, h = cv2.boundingRect(cnt)
            detections.append((x, y, w, h))

    return detections, magnitude, binary, morph_open, morph_close

def draw_boxes(img, boxes):
    output = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 0, 255), 3)
    return output

# Batch execute Pipeline
if os.path.exists(img_dir):
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    # Use sorted() to process images in alphabetical/numerical order
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(valid_exts)])
    
    print(f"Found {len(img_files)} images, starting batch processing...")

    for filename in img_files:
        img_path = os.path.join(img_dir, filename)
        img = cv2.imread(img_path)
        
        if img is not None:
            name, _ = os.path.splitext(filename)
            
            # Execute Pipeline
            detections, magnitude, binary, morph_open, morph_close = detect_stain(img)
            result = draw_boxes(img, detections)

            # ==========================================
            # ONLY save images if defects are detected!
            # ==========================================
            if len(detections) > 0:
                # (1) Save Morph Close image
                defect_save_path = os.path.join(defect_dir, f"{name}_defect.PNG")
                cv2.imwrite(defect_save_path, morph_close)

                # (2) Save Final Detection image
                final_save_path = os.path.join(results_dir, f"{name}_final.PNG")
                cv2.imwrite(final_save_path, result)
            
            print(f"[{filename}] Processing completed. Found {len(detections)} defect(s).")
        else:
            print(f"Unable to read image: {filename}")
            
    print("All images batch processing completed!")
else:
    print(f"Folder not found: {img_dir}. Please check if the test images folder path is correct.")