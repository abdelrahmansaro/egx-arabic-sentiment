"""
Why are most rows 'partial'? Prints which field is missing, and the year spread of what we do have.
Run:  python check_partial.py     (reads mubasher_articles_full.csv, changes nothing)
"""
import pandas as pd

d = pd.read_csv("mubasher_articles_full.csv").reset_index(drop=True)
d["no_date"] = d["publish_iso"].isna() | (d["publish_iso"].astype(str).str.strip() == "")
d["no_body"] = d["body"].isna() | (d["body"].astype(str).str.strip() == "")
p = d[d.status == "partial"]

print("status counts:", d.status.value_counts().to_dict())
print("\npartial rows:", len(p))
print("  missing date only :", int((p.no_date & ~p.no_body).sum()))
print("  missing body only :", int((~p.no_date & p.no_body).sum()))
print("  missing both      :", int((p.no_date & p.no_body).sum()))

print("\nextraction method on partial rows:")
print(p.method.fillna("none").replace("", "none").value_counts().to_string())

print("\nbody length of non-empty partial rows:")
print(p.loc[~p.no_body, "body_len"].describe().round(0).to_string())

ok_pos = d.index[d.status == "ok"]
par_pos = d.index[d.status == "partial"]
print("\nrow positions - ok:", (ok_pos.min(), ok_pos.max()) if len(ok_pos) else None,
      "| partial:", (par_pos.min(), par_pos.max()) if len(par_pos) else None)

yrs = pd.to_datetime(d.publish_iso, errors="coerce").dt.year
print("\nrows with a date, by year:")
print(yrs.value_counts().sort_index().to_string())

print("\n5 random partial rows (title | date | start of body):")
for _, r in p.sample(min(5, len(p)), random_state=1).iterrows():
    print("-", str(r.title)[:60], "|", r.publish_iso, "|", str(r.body)[:80].replace("\n", " "))
