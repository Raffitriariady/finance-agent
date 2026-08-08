import json
from eval_metrics import compute_prf1

def find_total_price_recursive(obj):
    """Mencari nilai total/total_price/grand_total di berbagai level JSON."""
    if isinstance(obj, dict):
        # 1. Cek langsung key total_price / grand_total / total_amount / total / totals
        for key in ["total_price", "grand_total", "total_amount", "total", "totals", "total_sales"]:
            if key in obj:
                val = obj[key]
                if isinstance(val, (str, int, float)):
                    return str(val)
                elif isinstance(val, list) and len(val) > 0:
                    return str(val[0])
                elif isinstance(val, dict):
                    res = find_total_price_recursive(val)
                    if res: return res
        
        # 2. Cek child dict lainnya (misal: 'receipt' -> {...})
        for k, v in obj.items():
            if isinstance(v, dict):
                res = find_total_price_recursive(v)
                if res: return res
    return ""

def find_menu_count_recursive(obj):
    """Mencari jumlah item menu dari key 'menu' atau 'items'."""
    if isinstance(obj, dict):
        # Cek key menu / items
        for key in ["menu", "items", "item"]:
            if key in obj:
                val = obj[key]
                if isinstance(val, list):
                    return len(val)
                elif isinstance(val, dict):
                    return 1
        
        # Cek jika ada total_items eksplisit
        if "total_items" in obj and str(obj["total_items"]).isdigit():
            return int(obj["total_items"])
            
        # Cek ke dalam dict anak
        for k, v in obj.items():
            if isinstance(v, dict):
                res = find_menu_count_recursive(v)
                if res > 0: return res
    return 0

def parse_any_vlm_output(raw_text):
    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}') + 1
        if start != -1 and end != -1:
            j = json.loads(raw_text[start:end])
            tp = find_total_price_recursive(j)
            mc = find_menu_count_recursive(j)
            return {'total_price': str(tp).strip(), 'menu_items_count': str(mc)}
    except Exception as e:
        pass
    return {'total_price': '', 'menu_items_count': '0'}

models = {}
with open('eval_results/vlm_only_accuracy_progress.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        m = row['vlm_model']
        if m not in models:
            models[m] = {'total': [], 'count': [], 'all': [], 'times': []}
        
        gt = row['ground_truth']
        pred = parse_any_vlm_output(row.get('raw_vlm_output', ''))
        
        models[m]['total'].append({'field': 'total_price', 'predicted': pred['total_price'], 'ground_truth': gt['total_price']})
        models[m]['count'].append({'field': 'menu_items_count', 'predicted': pred['menu_items_count'], 'ground_truth': gt['menu_items_count']})
        models[m]['all'].append({'field': 'total_price', 'predicted': pred['total_price'], 'ground_truth': gt['total_price']})
        models[m]['all'].append({'field': 'menu_items_count', 'predicted': pred['menu_items_count'], 'ground_truth': gt['menu_items_count']})
        if 'duration_s' in row: models[m]['times'].append(row['duration_s'])

print('\n' + '='*95)
print('HASIL EVALUASI MURNI SINGLE-STAGE (VLM-ONLY) PADA 100 RESI CORD-V2')
print('='*95)
print(f'{"Model VLM (Single-Stage)":<45} | {"Overall F1":<10} | {"Total F1":<10} | {"Count F1":<10} | {"Avg Latency":<10}')
print('-'*95)
for m, data in models.items():
    all_f1 = compute_prf1(data['all'])['f1']
    tot_f1 = compute_prf1(data['total'])['f1']
    cnt_f1 = compute_prf1(data['count'])['f1']
    avg_t = sum(data['times']) / len(data['times']) if data['times'] else 0.0
    print(f'{m[:45]:<45} | {all_f1:<10.4f} | {tot_f1:<10.4f} | {cnt_f1:<10.4f} | {avg_t:<8.2f}s')
print('='*95)
