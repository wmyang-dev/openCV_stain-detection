# Traditional CV Defect Detection Pipeline (OpenCV)

This project demonstrates a **traditional computer vision/image processing** for detecting stain-like defects using OpenCV.
Instead of deep learning, the system relies on **gradient analysis, threshold-based segmentation, and morphological processing** to localize defects.

Such approaches are still widely used in **industrial Automated Optical Inspection (AOI)** systems due to their **interpretability, efficiency, and low computational cost**.

# Dataset

The dataset used for this project is acquired from the [DAGM 2007 Competition Dataset – Optical Inspection](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection/data).

For this project, we use **Class 1** images to demonstrate the stain detection pipeline.

---

# Pipeline Overview

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'curve': 'linear', 'nodeSpacing': 20, 'rankSpacing': 30, 'diagramPadding': 8}, 'fontSize': 10}}%%
flowchart TD
A[Input] --> B[Greyscale]
B --> C[Gradient Analysis<br/>Sobel Operator]
C --> D[Low-Gradient Region Segmentation]
D --> E[Morphological Opening<br/>Noise Removal]
E --> F[Morphological Closing<br/>Hole Filling]
F --> G[Contour-based Region Filtering]
G --> H[Defect Localisation]

```

---

# Method

The defect detection process consists of the following steps:

### 1. Grayscale Conversion

The input image is converted to grayscale to simplify processing.

### 2. Gradient Analysis

Sobel operators are applied in the x and y directions to compute the **gradient magnitude**, which highlights texture differences in the image.

### 3. Low-Gradient Region Segmentation

Defects such as stains often appear as **smooth regions with low texture**.
An **inverse threshold** is applied to the gradient magnitude to segment these regions.

### 4. Morphological Processing

Two morphological operations refine the segmentation:

**Morphological Opening**

* Removes small noise regions in the background.

**Morphological Closing**

* Fills small holes inside detected stain regions.

### 5. Contour Filtering

Contours are extracted from the binary mask and filtered by **region area** to remove remaining noise.

### 6. Defect Localisation

Bounding boxes are generated around detected defect regions.

---

# Example Result

Pipeline visualisation:

```
Original → Gradient → Binary → Morph Open → Morph Close → Detection
```

Example detection result:


<img width="1907" height="341" alt="example result" src="https://github.com/user-attachments/assets/95403a55-b5c6-46e2-bd6a-8b7412e2f577" />


---

# Result Evaluation

To evaluate the detection performance, the detected defect image is overlayed on the labelled ground truth image.
This allows visual comparison between detected regions and true defect locations.
The overlay can highlight false positives, missed defects, and overall accuracy of the traditional CV pipeline.

Example defects overlay: 

<img width="1486" height="533" alt="defects overlay" src="https://github.com/user-attachments/assets/9c554511-5890-478b-b20a-ba12938ebcc7" />


Evaluation output:


<img width="430" height="224" alt="evaluation output" src="https://github.com/user-attachments/assets/48e47756-5f2a-45e8-a8c6-677e6cb37e92" />


# Key Concepts Demonstrated

* Traditional Computer Vision pipeline
* Gradient-based texture analysis
* Threshold-based image segmentation
* Morphological image processing
* Contour-based object filtering
* Defect localisation

