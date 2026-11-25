import json
m = json.load(open('outputs/l6_mtd_p2/mtd_raw.json', encoding='utf-8'))
items = m if isinstance(m, list) else m.get('segments', m.get('atoms', []))
for s in items:
    st, en = s.get('start', 0), s.get('end', 0)
    if 115 <= st <= 130:
        print(f"[{st:7.2f}-{en:7.2f}] win={s.get('window','?')} lab={s.get('local_label','?')}: {s.get('text','')}")
