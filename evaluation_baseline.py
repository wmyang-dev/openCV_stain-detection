import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Specify the test file paths (Baseline single image test)
# Replace with the actual filenames you want to test, e.g., the 0421 case
pred_path = "defect_results/0381_defect.PNG"  
label_path = "stain_Label/0381_label.PNG"  

def evaluate_single_image(pred_path, label_path):
    # Read images in grayscale
    pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    label_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

    if pred_img is None or label_img is None:
        print(f"Error: Cannot read images. Please check the file paths: \n- {pred_path}\n- {label_path}")
        return

    # Ensure pure binary images (0 or 255)
    _, pred_bin = cv2.threshold(pred_img, 127, 255, cv2.THRESH_BINARY)
    _, label_bin = cv2.threshold(label_img, 127, 255, cv2.THRESH_BINARY)

    # 2. Extract contours for both Ground Truth and Predictions
    pred_contours, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    label_contours, _ = cv2.findContours(label_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    total_gt = len(label_contours)
    total_pred = len(pred_contours)

    print("================ Evaluation Report ================")
    print(f"Ground Truth (Lazy Labels) Count : {total_gt}")
    print(f"Algorithm Prediction Count       : {total_pred}")
    print("---------------------------------------------------")

    # 3. Check for Hits (True Positives) and Misses (False Negatives)
    matched_gts = 0
    for i, gt_cnt in enumerate(label_contours):
        # Create a mask for this specific GT defect
        single_label_mask = np.zeros_like(label_bin)
        cv2.drawContours(single_label_mask, [gt_cnt], -1, 255, -1)

        # Check overlap with ALL predictions
        overlap = cv2.bitwise_and(single_label_mask, pred_bin)
        
        if cv2.countNonZero(overlap) > 0:
            matched_gts += 1
            print(f"[Hit] Ground Truth {i+1} was successfully detected.")
        else:
            print(f"[Miss] Ground Truth {i+1} was MISSED (False Negative)!")

    # 4. Check for False Alarms (False Positives)
    # Does the algorithm predict a defect where there is NO Ground Truth?
    false_alarms = 0
    for i, pred_cnt in enumerate(pred_contours):
        # Create a mask for this specific prediction
        single_pred_mask = np.zeros_like(pred_bin)
        cv2.drawContours(single_pred_mask, [pred_cnt], -1, 255, -1)

        # Check overlap with the COMPLETE Ground Truth map
        overlap = cv2.bitwise_and(single_pred_mask, label_bin)
        
        # If the prediction hits ZERO pixels of the Ground Truth, it's a false alarm!
        if cv2.countNonZero(overlap) == 0:
            false_alarms += 1
            print(f"[False Alarm] Prediction {i+1} is completely outside the GT area!")

    # 5. Final Verdict
    print("--------------------- Summary ---------------------")
    if matched_gts == total_gt and false_alarms == 0:
        print("SUCCESSFUL DETECTIONS (All defects found, zero false alarms)")
    elif matched_gts == total_gt and false_alarms > 0:
        print(f"SUCCESS with WARNING: All defects found, but triggered {false_alarms} False Alarm(s).")
    else:
        print(f"FAILED: Algorithm missed {total_gt - matched_gts} defect(s).")
    print("===================================================")

    # 6. Visualization: Color Overlay
    overlay_img = np.zeros((pred_img.shape[0], pred_img.shape[1], 3), dtype=np.uint8)
    overlay_img[:, :, 1] = label_bin  # Green: Ground Truth
    overlay_img[:, :, 0] = pred_bin   # Red: Prediction

    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(label_bin, cmap='gray')
    plt.title(f"Ground Truth Label\n({total_gt} lazy defect region(s))")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(pred_bin, cmap='gray')
    plt.title(f"Algorithm Prediction\n({total_pred} precise defect(s))")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(overlay_img)
    plt.title("Overlay Evaluation\n(Green: Label, Red: Pred, Yellow: Match)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

# Run the evaluation
evaluate_single_image(pred_path, label_path)