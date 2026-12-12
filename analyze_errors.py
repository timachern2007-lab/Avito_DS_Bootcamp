import json
import pandas as pd

oof = pd.read_csv("outputs/oof_roberta.csv", dtype={"chat_id": str}, keep_default_na=False)
val = pd.read_csv("data/val.csv", dtype={"chat_id": str}, keep_default_na=False)
df = oof.merge(val[["chat_id", "payload"]], on="chat_id")

def short_chat(payload_str: str) -> str:
    msgs = json.loads(payload_str)
    return " | ".join(f"{'Прод' if m['side'] else 'Пок'}: {m['text'].strip()}" for m in msgs)

err = df[df["target"] != df["pred_global_th"]].copy()
print(f"Всего ошибок на val: {len(err)} из {len(df)}")

ws = err[(err["target"] != "NONE") & (err["pred_global_th"] != "NONE")]
is_bnd = ws.apply(lambda r: (r["target"] in r["pred_global_th"]) or (r["pred_global_th"] in r["target"]), axis=1)
print(f"WrongSpan: {len(ws)} | границы: {is_bnd.sum()} ({is_bnd.mean():.1%}) | другое число: {(~is_bnd).sum()} ({(~is_bnd).mean():.1%})\n")

for vert in ["Services", "Realty"]:
    sub = err[err["vertical"] == vert]
    print(f"================ {vert} (ошибок: {len(sub)}) ================")
    for r in sub.head(20).itertuples():
        print(f"target={r.target!r} | pred={r.pred_global_th!r} (raw={r.raw_pred!r}, score={r.score:.3f})")
        print(f"  {short_chat(r.payload)[:260]}\n")