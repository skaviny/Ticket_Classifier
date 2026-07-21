import pandas as pd


def _find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: try fuzzy lowercase match
    lowers = {col: col.strip().lower() for col in df.columns}
    for cand in candidates:
        cand_low = cand.lower()
        for col, low in lowers.items():
            if cand_low in low or low in cand_low:
                return col
    return None


def load_data(file_path):
    df = pd.read_csv(file_path)

    subj_col = _find_column(df, ["Subject", "Ticket Subject", "ticket subject", "Ticket_Subject"]) 
    body_col = _find_column(df, ["Body", "Ticket Description", "ticket description", "Ticket_Body", "Ticket Description"])
    category_col = _find_column(df, ["Category", "Ticket Type", "ticket type", "Ticket_Type"])

    # Normalize subject/body
    if subj_col:
        df["Subject"] = df[subj_col].fillna("")
    else:
        df["Subject"] = ""

    if body_col:
        df["Body"] = df[body_col].fillna("")
    else:
        df["Body"] = ""

    # Normalize category/label
    if category_col:
        df["Category"] = df[category_col].fillna("Unknown")
    else:
        if "Category" not in df.columns:
            if "Ticket Status" in df.columns:
                df["Category"] = df["Ticket Status"].fillna("Unknown")
            else:
                df["Category"] = "Unknown"

    df["Text"] = df["Subject"].astype(str) + " " + df["Body"].astype(str)

    return df