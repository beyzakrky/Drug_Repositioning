import pandas as pd
d = pd.read_csv("data/raw/moa/drug.target.interaction.tsv", sep="\t")
print(d.shape)
print(d["MOA"].value_counts(dropna=False))
m = d[d["MOA"] == 1]
print("MoA'sı olan ilaç sayısı:", m["DRUG_NAME"].nunique())
print(m["ACTION_TYPE"].value_counts().head(10))
print(m[["DRUG_NAME", "TARGET_NAME", "ACTION_TYPE"]].head(8).to_string())