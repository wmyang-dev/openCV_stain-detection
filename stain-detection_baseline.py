import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Specify the test image path for Class 1
img_path = "stain_Test/0002.PNG" 
save_dir = "results"
os.makedirs(save_dir, exist_ok=True)

def detect_stain(img):
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Calculate Texture Gradient (Sobel)
    # Grid background produces high-gradient white noise, while smooth stains become low-gradient "black holes"
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobelx, sobely)
    magnitude = cv2.convertScaleAbs(magnitude)

    # 3. Inverse Thresholding
    # Update threshold to 40: Convert low-gradient black holes into pure white (255) binary image
    _, binary = cv2.threshold(magnitude, 40, 255, cv2.THRESH_BINARY_INV)

    # 4. Morphological Cleaning
    # Step 1: Use Open (Erosion then Dilation) to completely remove tiny white noise dots in the background
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph_open = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Step 2: Use Close (Dilation then Erosion) to fill in any small black holes inside the stain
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

    # Update return variables for visualization
    return detections, magnitude, binary, morph_open, morph_close

def draw_boxes(img, boxes):
    output = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 0, 255), 3)
    return output

# Execute Pipeline
img = cv2.imread(img_path)
if img is not None:
    detections, magnitude, binary, morph_open, morph_close = detect_stain(img)
    result = draw_boxes(img, detections)

    cv2.imwrite(os.path.join(save_dir, "class1_result.png"), result)

    # Deluxe Portfolio Visualization
    # Separate each step to create a 6-image plot, perfectly demonstrating the pipeline's logic
    images = [img, magnitude, binary, morph_open, morph_close, result]
    titles = [
        "1. Original", 
        "2. Gradient (Sobel)", 
        "3. Raw Binary (Inv)", 
        "4. Morph Open (Remove Noise)", 
        "5. Morph Close (Fill Holes)", 
        "6. Final Detection"
    ]

    # Widen the figure to accommodate 6 images
    plt.figure(figsize=(24, 4)) 
    for i in range(len(images)):
        plt.subplot(1, 6, i+1)
        plt.imshow(images[i], cmap="gray" if i<5 else None)
        plt.title(titles[i])
        plt.axis("off")
    plt.tight_layout()
    plt.show()
    
    print("Processing finished. Found {} stain(s).".format(len(detections)))
else:
    print("Image not found. Please check the img_path.")