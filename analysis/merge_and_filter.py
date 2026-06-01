import csv
import os

MAIN_CSV = "data/wmt25-genmt-humeval.csv"
ES_CSV = "en-es_dataset.csv"
OUTPUT_CSV = "data/wmt25-final-dataset.csv"

# Target language pairs to keep
KEEP_PAIRS = {"en-ru", "en-cs", "en-et", "cs-de", "en-es"}

# Desired output columns (standardizing to our main structure)
FIELDS = [
    "doc_id", "src_lang", "tgt_lang", "domain", "system", 
    "src_text", "ref_text", "sys_text", "annotator", "score", "errors", "duration_seconds"
]

def map_es_row(row):
    """Map columns from en-es_dataset.csv to the standard schema."""
    # Source columns: segment_id, document_id, system, source, reference, target, human_score
    return {
        "doc_id": row.get("document_id", ""),
        "src_lang": "en",
        "tgt_lang": "es",
        "domain": "unknown", # Could infer from document_id if needed
        "system": row.get("system", ""),
        "src_text": row.get("source", ""),
        "ref_text": row.get("reference", ""),
        "sys_text": row.get("target", ""),
        "annotator": "unknown_es",
        "score": row.get("human_score", ""),
        "errors": "[]", # Standard empty errors for consistency
        "duration_seconds": ""
    }

def main():
    if not os.path.exists(MAIN_CSV):
        print(f"Error: {MAIN_CSV} not found.")
        return
    if not os.path.exists(ES_CSV):
        print(f"Error: {ES_CSV} not found.")
        return

    kept_rows = 0
    with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f_out:
        writer = csv.DictWriter(f_out, fieldnames=FIELDS)
        writer.writeheader()

        # Process main dataset
        print(f"Processing main dataset ({MAIN_CSV})...")
        with open(MAIN_CSV, 'r', encoding='utf-8') as f_in:
            reader = csv.DictReader(f_in)
            for row in reader:
                lp = row.get("src_lang", "") + "-" + row.get("tgt_lang", "")
                
                # Check target pairs (exact match, some pairs might be en-ru_RU, etc)
                base_lp = "-".join([parts.split("_")[0] for parts in lp.split("-")]) if "-" in lp else lp
                
                # Specifically matching the exact prefixes required
                if (lp.startswith("en-ru") or 
                    lp.startswith("en-cs") or 
                    lp.startswith("en-et") or 
                    lp.startswith("cs-de")):
                    
                    writer.writerow(row)
                    kept_rows += 1

        # Process Spanish dataset
        print(f"Processing Spanish dataset ({ES_CSV})...")
        with open(ES_CSV, 'r', encoding='utf-8') as f_es:
            es_reader = csv.DictReader(f_es)
            for row in es_reader:
                # Basic validation
                src = row.get("source", "").strip()
                tgt = row.get("target", "").strip()
                ref = row.get("reference", "").strip()
                score = row.get("human_score", "").strip()
                
                if src and tgt and ref and score:
                    mapped_row = map_es_row(row)
                    writer.writerow(mapped_row)
                    kept_rows += 1

    print(f"Done! Final dataset saved to {OUTPUT_CSV}")
    print(f"Total rows kept: {kept_rows}")

if __name__ == "__main__":
    main()
