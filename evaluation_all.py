import cv2
import numpy as np
import os
import csv

# Define directories
label_dir = "stain_Label"          
pred_dir = "defect_results"
# store the final evaluation report in CSV format
csv_output_path = "evaluation_report.csv"

def evaluate_dataset(label_dir, pred_dir):
    if not os.path.exists(label_dir):
        print(f"Error: Label directory '{label_dir}' not found.")
        return

    # Find all label files
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    label_files = sorted([f for f in os.listdir(label_dir) if f.lower().endswith(valid_exts) and "label" in f])
    
    total_label_images = len(label_files)
    if total_label_images == 0:
        print(f"No label images found in '{label_dir}'.")
        return

    print("================ Dataset Evaluation Started ================")
    print(f"Total labeled images to process: {total_label_images}")
    print("------------------------------------------------------------")

    # Metrics counters
    successful_images = 0
    total_gt_defects = 0
    total_hits = 0
    total_false_alarms = 0
    
    # List to store results for CSV
    detailed_results = []

    for label_filename in label_files:
        # Extract base name (e.g., "0002_label.PNG" -> "0002")
        base_name = label_filename.replace("_label.PNG", "").replace("_label.png", "")
        pred_filename = f"{base_name}_defect.PNG"
        
        label_path = os.path.join(label_dir, label_filename)
        pred_path = os.path.join(pred_dir, pred_filename)

        # Read Ground Truth label
        label_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if label_img is None:
            continue
        _, label_bin = cv2.threshold(label_img, 127, 255, cv2.THRESH_BINARY)
        label_contours, _ = cv2.findContours(label_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        gt_count = len(label_contours)
        total_gt_defects += gt_count

        # Read Prediction (If file doesn't exist, it means the algorithm found 0 defects)
        if os.path.exists(pred_path):
            pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            _, pred_bin = cv2.threshold(pred_img, 127, 255, cv2.THRESH_BINARY)
        else:
            # Create a blank (all black) image if prediction file is missing
            pred_bin = np.zeros_like(label_bin)

        pred_contours, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 1. Check Hits
        matched_gts = 0
        for gt_cnt in label_contours:
            single_label_mask = np.zeros_like(label_bin)
            cv2.drawContours(single_label_mask, [gt_cnt], -1, 255, -1)
            
            overlap = cv2.bitwise_and(single_label_mask, pred_bin)
            if cv2.countNonZero(overlap) > 0:
                matched_gts += 1
                total_hits += 1

        # 2. Check False Alarms
        false_alarms = 0
        for pred_cnt in pred_contours:
            single_pred_mask = np.zeros_like(pred_bin)
            cv2.drawContours(single_pred_mask, [pred_cnt], -1, 255, -1)
            
            overlap = cv2.bitwise_and(single_pred_mask, label_bin)
            if cv2.countNonZero(overlap) == 0:
                false_alarms += 1
                total_false_alarms += 1

        # 3. Image-level Success Verification
        is_success = (matched_gts == gt_count and false_alarms == 0)
        status = "Success" if is_success else "Failed"
        
        if is_success:
            successful_images += 1
        else:
            print(f"[Failed Case] {base_name}: Found {matched_gts}/{gt_count} defects, {false_alarms} false alarm(s).")

        # Save result for CSV
        detailed_results.append({
            "Filename": base_name,
            "GT_Count": gt_count,
            "Hits": matched_gts,
            "False_Alarms": false_alarms,
            "Status": status
        })

    # ==========================================
    # Final Metrics Calculation
    # ==========================================
    accuracy = (successful_images / total_label_images) * 100
    recall = (total_hits / max(1, total_gt_defects)) * 100

    # ==========================================
    # Writing to CSV
    # ==========================================
    with open(csv_output_path, mode='w', newline='') as file:
        fieldnames = ["Filename", "GT_Count", "Hits", "False_Alarms", "Status"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        for row in detailed_results:
            writer.writerow(row)
        
        # Add summary rows at the end of CSV
        writer.writerow({}) # Empty row for spacing
        writer.writerow({"Filename": "SUMMARY REPORT"})
        writer.writerow({"Filename": "Total Images Evaluated", "GT_Count": total_label_images})
        writer.writerow({"Filename": "Successful Images", "GT_Count": successful_images})
        writer.writerow({"Filename": "Image-Level Accuracy (%)", "GT_Count": f"{accuracy:.2f}"})
        writer.writerow({"Filename": "Total GT Defects", "GT_Count": total_gt_defects})
        writer.writerow({"Filename": "Total Hits", "GT_Count": total_hits})
        writer.writerow({"Filename": "Defect-Level Recall (%)", "GT_Count": f"{recall:.2f}"})
        writer.writerow({"Filename": "Total False Alarms", "GT_Count": total_false_alarms})

    print("====================== Final Report ======================")
    print(f"Total Images Evaluated : {total_label_images}")
    print(f"Successful Images      : {successful_images}")
    print(f"Image-Level Accuracy   : {accuracy:.2f} %")
    print("----------------------------------------------------------")
    print(f"Total GT Defects       : {total_gt_defects}")
    print(f"Total Defects Hit      : {total_hits} (Recall: {recall:.2f}%)")
    print(f"Total False Alarms     : {total_false_alarms}")
    print(f"Results saved to: {csv_output_path}")
    print("==========================================================")

# Run the batch evaluation
if __name__ == "__main__":
    evaluate_dataset(label_dir, pred_dir)