import cv2
import numpy as np
import pandas as pd
import os

def process_pair(golden_path, test_path):
    
    """
    Takes golden and test image paths,
    aligns them, preprocesses, and generates a filled diff mask.
    Returns the final mask.
    """
    # ---- Step 1: Read images ---- #
    img1 = cv2.imread(golden_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None:
        print(f"Error reading {golden_path} or {test_path}")
        return None

    # ---- Step 2: ORB Feature Detection + Homography ---- #
    orb = cv2.SIFT_create(20000)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    if len(matches) < 4:
        print(f"Not enough matches between {golden_path} and {test_path}")
        return None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

    H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    aligned_img2 = cv2.warpPerspective(img2, H, (img1.shape[1], img1.shape[0]))

    # ---- Step 3: Blur + Sharpen ---- #
    blur1 = cv2.GaussianBlur(img1, (5, 5), 0)
    blur2 = cv2.GaussianBlur(aligned_img2, (5, 5), 0)

    sharpen_kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
    sharp1 = cv2.filter2D(blur1, -1, sharpen_kernel)
    sharp2 = cv2.filter2D(blur2, -1, sharpen_kernel)

    # ---- Step 4: Background Subtraction ---- #
    diff = cv2.absdiff(sharp1, sharp2)

    # ---- Step 5: Threshold ---- #
    _, mask = cv2.threshold(diff, 110, 255, cv2.THRESH_BINARY)

    # ---- Step 6: Morphological Cleaning ---- #
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # ---- Step 7: Fill Contours ---- #
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(clean_mask)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)

    return filled_mask

def process(csv_path, output_dir="output"):
    """
    Reads CSV with columns: golden, test, label
    Generates diff masks and saves them in output_dir/diff
    Updates CSV with diff_path column.
    """
    df = pd.read_csv(csv_path)

    diff_dir = os.path.join(output_dir, "diff")
    os.makedirs(diff_dir, exist_ok=True)

    diff_paths = []

    for idx, row in df.iterrows():
        golden_path = row["image1"]
        test_path = row["image2"]

        mask = process_pair(golden_path, test_path)
        if mask is None:
            diff_paths.append(None)
            continue

        diff_path = os.path.join(diff_dir, f"diff_{idx}.png")
        cv2.imwrite(diff_path, mask)
        diff_paths.append(diff_path)

    df["diff_path"] = diff_paths

    updated_csv = os.path.join(output_dir, "updated_dataset.csv")
    df.to_csv(updated_csv, index=False)

    print(f" Processing complete. Diff masks saved in {diff_dir}")
    print(f" Updated CSV saved at {updated_csv}")

    return df

csv_path = "dataset/pairs/train_pairs.csv"   #CSV with columns: golden, test, label
output_dir = "dataset/pairs/diffs"

df_updated = process(csv_path, output_dir)
df_updated.head()