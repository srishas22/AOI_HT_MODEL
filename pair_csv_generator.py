import os
import csv

def generate_pairs_csv(golden_dir, clean_dir, trojan_dir, output_csv):
    golden_files = os.listdir(golden_dir)
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image1', 'image2', 'label'])

        for golden_file in golden_files:
            pcb_id = os.path.splitext(golden_file)[0]

            # Clean pairs (label=1)
            for clean in os.listdir(clean_dir):
                if clean.startswith(pcb_id):
                    writer.writerow([
                        os.path.join(golden_dir, golden_file),
                        os.path.join(clean_dir, clean),
                        1
                    ])

            # Trojan pairs (label=0)
            for trojan in os.listdir(trojan_dir):
                if trojan.startswith(pcb_id):
                    writer.writerow([
                        os.path.join(golden_dir, golden_file),
                        os.path.join(trojan_dir, trojan),
                        0
                    ])

# To generate csv for train and test data:
generate_pairs_csv('dataset/Train/GOLDEN_IMAGES', 'dataset/Train/CLEAN_IMAGES', 'dataset/Train/TROJAN_IMAGES', 'dataset/pairs/train_pairs.csv')
generate_pairs_csv('dataset/Test/CLEAN_IMAGES', 'dataset/Test/CLEAN_IMAGES', 'dataset/Test/TROJAN_IMAGES','dataset/pairs/test_pairs.csv')
