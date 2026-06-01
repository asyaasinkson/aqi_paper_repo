import csv
import collections
import os

INPUT_CSV = "data/wmt25-final-dataset.csv"
OUTPUT_HTML = "analysis/dataset_composition_report.html"

def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found.")
        return

    print(f"Reading {INPUT_CSV}...")
    
    total_rows = 0
    lang_pairs = collections.Counter()
    systems = collections.Counter()
    domains = collections.Counter()
    
    # Store unique sources per language pair
    unique_sources_per_lp = collections.defaultdict(set)

    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            
            # Extract fields
            # doc_id example: cs-de_DE_#_news_#_blesk.cz.112043_#_0
            doc_id = row.get("doc_id", "")
            lp = row.get("src_lang", "") + "-" + row.get("tgt_lang", "")
            if not lp or lp == "-":
                lp = doc_id.split('_#_')[0] if '_#_' in doc_id else "unknown"
                
            sys = row.get("system", "unknown")
            dom = row.get("domain", "unknown")
            src_text = row.get("src_text", "")
            
            lang_pairs[lp] += 1
            systems[sys] += 1
            domains[dom] += 1
            unique_sources_per_lp[lp].add(src_text)

    # Function to generate HTML table from Counter
    def build_table(title, counter, col1_name):
        html = f"<h3>{title}</h3>"
        html += "<table><thead><tr>"
        html += f"<th>{col1_name}</th><th>Row Count</th><th>Percentage</th>"
        html += "</tr></thead><tbody>"
        
        for name, count in counter.most_common():
            pct = (count / total_rows) * 100 if total_rows > 0 else 0
            html += f"<tr><td>{name}</td><td>{count:,}</td><td>{pct:.1f}%</td></tr>"
            
        html += "</tbody></table>"
        return html

    # Build HTML
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dataset Composition Report (FINAL)</title>
        <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; padding: 40px; color: #333; line-height: 1.6; background-color: #f4f7f6; }}
            .container {{ max-width: 1000px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
            h1, h2, h3 {{ color: #2c3e50; border-bottom: 2px solid #ecf0f1; padding-bottom: 10px; }}
            .summary-box {{ display: flex; gap: 20px; margin-bottom: 30px; flex-wrap: wrap; }}
            .stat-card {{ background: #3498db; color: white; padding: 20px; border-radius: 8px; flex: 1; min-width: 200px; text-align: center; }}
            .stat-card.orange {{ background: #e67e22; }}
            .stat-card.green {{ background: #2ecc71; }}
            .stat-card.purple {{ background: #9b59b6; }}
            .stat-value {{ font-size: 32px; font-weight: bold; }}
            .stat-label {{ font-size: 14px; text-transform: uppercase; letter-spacing: 1px; opacity: 0.9; }}
            .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 40px; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 15px; background: white; }}
            th, td {{ padding: 12px; border-bottom: 1px solid #ddd; text-align: left; }}
            th {{ background-color: #ecf0f1; color: #2c3e50; }}
            tr:hover {{ background-color: #f9f9f9; }}
            @media (max-width: 768px) {{ .grid {{ grid-template-columns: 1fr; }} }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Разбор состава датасета (Финальный)</h1>
            <p>Отчет сгенерирован по финальному датасету ({INPUT_CSV}). Включены заданные языки: en-ru, en-cs, en-et, cs-de, en-es.</p>
            
            <div class="summary-box">
                <div class="stat-card">
                    <div class="stat-value">{total_rows:,}</div>
                    <div class="stat-label">Всего строк (Оценок)</div>
                </div>
                <div class="stat-card orange">
                    <div class="stat-value">{len(lang_pairs)}</div>
                    <div class="stat-label">Языковых пар</div>
                </div>
                <div class="stat-card green">
                    <div class="stat-value">{len(systems)}</div>
                    <div class="stat-label">MT Систем</div>
                </div>
                <div class="stat-card purple">
                    <div class="stat-value">{len(domains)}</div>
                    <div class="stat-label">Доменов (Тематик)</div>
                </div>
            </div>
            
            <div class="grid">
                <div>
                    {build_table("🌐 Распределение по языкам", lang_pairs, "Языковая пара")}
                    
                    <h3>✍️ Уникальные тексты по языкам</h3>
                    <table>
                        <thead><tr><th>Языковая пара</th><th>Уникальных исходников</th></tr></thead>
                        <tbody>
"""
    
    for lp, sources in sorted(unique_sources_per_lp.items(), key=lambda x: len(x[1]), reverse=True):
        html += f"<tr><td>{lp}</td><td>{len(sources):,}</td></tr>"
        
    html += """
                        </tbody>
                    </table>
                </div>
                
                <div>
                    {build_table("🤖 Распределение по системам перевода", systems, "Система (Модель)")}
                    {build_table("📚 Распределение по доменам", domains, "Домен (Тематика)")}
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
        
    print(f"Report generated: {OUTPUT_HTML}")

if __name__ == "__main__":
    main()
