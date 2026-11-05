import json
from pathlib import Path

def load_facts(path: Path) -> dict:
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def find_products(facts: dict, category: str, size_mm=None, length=None, unit=None, gauge=None, cores=None) -> list[dict]:
    cat = facts["categories"].get(category)
    if cat is None:
        return []
    results = []
    for r in cat["records"]:
        if size_mm is not None and r["size_mm"] != size_mm:
            continue
        if length is not None and r["length"] != length:
            continue    
        if unit is not None and r["unit"] != unit:
            continue    
        if  gauge is not None and r["gauge"] != gauge:
            continue
        if cores is not None and r["cores"] != cores:
            continue
        results.append(r) 
    return results

def quotable_price(facts: dict, record: dict) -> int | None:
    cat = facts["categories"].get(record["category"])
    if cat is None or not cat.get("quote_price", False):             
        return None
    return record["price_inr"]           

def price_answer(facts: dict, category: str, size_mm=None, length=None, cores=None, gauge=None) -> dict:
    rows = find_products(facts, category, size_mm=size_mm, length=length, cores=cores, gauge=gauge)
    if not rows:
        return {"status": "not_found"}
    options = []
    for r in rows[:5]:  # limit to 5 options
        options.append({
            "label": r["label"],
            "gauge": r["gauge"],
            "length": r["length"],
            "unit": r["unit"],
            "price_inr": quotable_price(facts, r),
        })
    if len(rows) == 1:
        return {"status": "found", "product": options[0]}
    return {"status": "multiple", "count": len(rows), "options": options}
