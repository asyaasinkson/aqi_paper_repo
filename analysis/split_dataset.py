import csv
import os
import glob
from collections import defaultdict

INPUT_CSV = "data/wmt25-final-dataset.csv"
OUTPUT_DIR = "data/splits"

def get_lp(row):
    lp = row.get("src_lang", "") + "-" + row.get("tgt_lang", "")
    if not lp or lp == "-":
        doc_id = row.get("doc_id", "")
        lp = doc_id.split('_#_')[0] if '_#_' in doc_id else "unknown"
    return lp

def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found.")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"Cleaning old splits in {OUTPUT_DIR}...")
    for f in glob.glob(f"{OUTPUT_DIR}/*.csv"):
        os.remove(f)

    print(f"Reading {INPUT_CSV}...")
    
    # 1. Group by Language Pair
    by_lang = defaultdict(list)
    header = []
    
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        # Using index 1 and 2 for src_lang and tgt_lang based on header assumption
        # Better yet, read as dict to reliably group, then use dict writer
        
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        dict_reader = csv.DictReader(f)
        for row in dict_reader:
            lp = get_lp(row)
            # Normalize lp name for filenames (e.g. en-ru_RU -> en-ru)
            base_lp = "-".join([parts.split("_")[0] for parts in lp.split("-")]) if "-" in lp else lp
            by_lang[base_lp].append(row)
            
    # 2. Split each language into 2 chunks
    total_chunks_created = 0
    for lp, rows in by_lang.items():
        total_rows = len(rows)
        midpoint = total_rows // 2
        
        chunk1 = rows[:midpoint]
        chunk2 = rows[midpoint:]
        
        # Write chunk 1
        path1 = os.path.join(OUTPUT_DIR, f"{lp}_chunk_1.csv")
        with open(path1, 'w', encoding='utf-8', newline='') as f1:
            writer = csv.DictWriter(f1, fieldnames=header)
            writer.writeheader()
            writer.writerows(chunk1)
            total_chunks_created += 1
            
        # Write chunk 2
        path2 = os.path.join(OUTPUT_DIR, f"{lp}_chunk_2.csv")
        with open(path2, 'w', encoding='utf-8', newline='') as f2:
            writer = csv.DictWriter(f2, fieldnames=header)
            writer.writeheader()
            writer.writerows(chunk2)
            total_chunks_created += 1
            
        print(f"Language: {lp} | Split into 2 files ({len(chunk1)} and {len(chunk2)} rows)")

    print(f"Done! Created {total_chunks_created} files in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
