import csv
import os

INPUT_CSV = "data/wmt25-genmt-humeval.csv"
OUTPUT_CSV = "data/wmt25-genmt-humeval-strict.csv"

def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found.")
        return

    print(f"Reading {INPUT_CSV} and applying strict filters...")
    
    total_processed = 0
    kept_rows = 0
    discarded_rows = 0

    with open(INPUT_CSV, 'r', encoding='utf-8') as f_in, \
         open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f_out:
        
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
        writer.writeheader()
        
        for row in reader:
            total_processed += 1
            
            src = row.get("src_text", "").strip()
            tgt = row.get("sys_text", "").strip()
            ref = row.get("ref_text", "").strip()
            score = row.get("score", "").strip()
            
            if src and tgt and ref and score:
                writer.writerow(row)
                kept_rows += 1
            else:
                discarded_rows += 1

            if total_processed % 50000 == 0:
                print(f"Processed {total_processed} rows... Kept: {kept_rows}")

    print(f"Done! Saved to {OUTPUT_CSV}")
    print(f"Total processed: {total_processed}")
    print(f"Kept (Valid): {kept_rows}")
    print(f"Discarded (Incomplete): {discarded_rows}")
    
    # Replace the old file with the new strictly filtered one
    os.replace(OUTPUT_CSV, INPUT_CSV)
    print(f"Replaced original {INPUT_CSV} with strictly filtered data.")

if __name__ == "__main__":
    main()
