"""
ChronosLedger - Batch Splitter
==============================
Builds the two incremental batches required by Stage 1 of the problem statement
from the 4 raw Olist CSVs.

Batch 1: all orders, order_items, customers + 90% of order_payments
         (payments for ~10% of orders are held back to simulate delayed
         payment-gateway callbacks).
Batch 2: the held-back payments
         + ~5% replayed duplicate rows (exact copies of Batch 1 rows, all 4 tables)
         + ~1% orphan payments (payments for order_ids that do not exist)
         + ~2% injected invalid rows (null keys, negative price/freight,
           payment_value <= 0, malformed timestamps)

Output layout (mirrors the S3 bronze/ layout, so the uploader can copy 1:1):
    <out>/batch_id=1/table=orders/orders.csv
    <out>/batch_id=1/table=order_items/order_items.csv
    <out>/batch_id=1/table=payments/payments.csv
    <out>/batch_id=1/table=customers/customers.csv
    <out>/batch_id=1/_manifest.json
    <out>/batch_id=2/...same tables...
    <out>/batch_id=2/_manifest.json

Deterministic: the same --seed always produces the same batches.

Usage:
    python splitter/splitter.py --raw data/raw --out data/batches --seed 42
"""

import argparse
import hashlib
import json
import random
import string
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Raw file name -> logical table name used in bronze/silver
RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "customers": "olist_customers_dataset.csv",
}

# Natural keys (used only to pick rows sensibly and to report counts)
NATURAL_KEYS = {
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "customers": ["customer_id"],
}

BAD_TIMESTAMPS = ["2017-13-45 10:00:00", "not_a_date", "31/02/2018 25:61:00", ""]


def load_raw(raw_dir: Path) -> dict:
    """Read every column as text so we write the rows back exactly as they came."""
    tables = {}
    for table, fname in RAW_FILES.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        tables[table] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return tables


def random_order_id(rng: random.Random, existing: set) -> str:
    """32-char lowercase hex id that looks real but is not in the orders table."""
    while True:
        oid = "".join(rng.choice("0123456789abcdef") for _ in range(32))
        if oid not in existing:
            return oid


def hold_back_payments(payments: pd.DataFrame, rate: float, seed: int):
    """
    Hold back ALL payment rows of ~`rate` of the orders (not random single rows).
    That way every held-back order is cleanly UNPAID_PENDING after Batch 1,
    instead of looking like a partial AMOUNT_MISMATCH.
    """
    order_ids = payments["order_id"].drop_duplicates()
    held_orders = set(order_ids.sample(frac=rate, random_state=seed))
    held_mask = payments["order_id"].isin(held_orders)
    return payments[~held_mask].copy(), payments[held_mask].copy(), held_orders


def make_duplicates(df: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Exact copies of rows that were already sent in Batch 1 (network retries)."""
    return df.sample(frac=rate, random_state=seed).copy()


def make_orphans(payments: pd.DataFrame, n: int, existing_orders: set, rng: random.Random) -> pd.DataFrame:
    """Valid-looking payments for order_ids that do not exist in orders."""
    types = ["credit_card", "boleto", "voucher", "debit_card"]
    rows = []
    for _ in range(n):
        rows.append({
            "order_id": random_order_id(rng, existing_orders),
            "payment_sequential": "1",
            "payment_type": rng.choice(types),
            "payment_installments": str(rng.randint(1, 10)),
            "payment_value": f"{rng.uniform(10, 500):.2f}",
        })
    return pd.DataFrame(rows, columns=payments.columns)


def make_invalid(table: str, df: pd.DataFrame, n: int, rng: random.Random, seed: int) -> pd.DataFrame:
    """
    Copies of real rows with exactly one field broken. Each row gets an
    `_injected_reason` used only for the manifest (dropped before writing).
    """
    base = df.sample(n=n, random_state=seed, replace=len(df) < n).copy().reset_index(drop=True)
    reasons = []
    for idx in range(len(base)):
        if table == "orders":
            choice = rng.choice(["null_key", "bad_ts", "bad_ts"])
            if choice == "null_key":
                base.at[idx, "order_id"] = ""
            else:
                col = rng.choice(["order_purchase_timestamp", "order_estimated_delivery_date"])
                base.at[idx, col] = rng.choice(BAD_TIMESTAMPS)
        elif table == "order_items":
            choice = rng.choice(["null_key", "neg_price", "neg_freight"])
            if choice == "null_key":
                base.at[idx, "order_id"] = ""
            elif choice == "neg_price":
                base.at[idx, "price"] = f"-{rng.uniform(1, 300):.2f}"
            else:
                base.at[idx, "freight_value"] = f"-{rng.uniform(1, 50):.2f}"
        elif table == "payments":
            choice = rng.choice(["null_key", "zero_payment", "neg_payment"])
            if choice == "null_key":
                base.at[idx, "order_id"] = ""
            elif choice == "zero_payment":
                base.at[idx, "payment_value"] = "0.00"
            else:
                base.at[idx, "payment_value"] = f"-{rng.uniform(1, 300):.2f}"
        elif table == "customers":
            choice = "null_key"
            base.at[idx, "customer_id"] = ""
        reasons.append(choice)
    base["_injected_reason"] = reasons
    return base


def write_table(df: pd.DataFrame, out_dir: Path, batch_id: int, table: str) -> dict:
    path = out_dir / f"batch_id={batch_id}" / f"table={table}" / f"{table}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": str(path.relative_to(out_dir)).replace("\\", "/"), "rows": len(df), "sha256": sha}


def build(raw_dir: Path, out_dir: Path, seed: int, hold_rate: float, dup_rate: float,
          orphan_rate: float, invalid_rate: float) -> None:
    rng = random.Random(seed)
    np.random.seed(seed)
    t = load_raw(raw_dir)
    existing_orders = set(t["orders"]["order_id"])
    created_at = datetime.now(timezone.utc).isoformat()

    # ---------------- Batch 1 ----------------
    pay_b1, pay_held, held_orders = hold_back_payments(t["payments"], hold_rate, seed)
    b1 = {"orders": t["orders"], "order_items": t["order_items"],
          "payments": pay_b1, "customers": t["customers"]}

    files_b1 = [write_table(df, out_dir, 1, name) for name, df in b1.items()]
    manifest_b1 = {
        "batch_id": 1, "seed": seed, "created_at": created_at,
        "files": files_b1,
        "counts": {
            "orders": len(b1["orders"]), "order_items": len(b1["order_items"]),
            "payments_sent": len(pay_b1), "customers": len(b1["customers"]),
            "payments_held_back": len(pay_held),
            "orders_with_held_back_payments": len(held_orders),
        },
    }
    (out_dir / "batch_id=1" / "_manifest.json").write_text(json.dumps(manifest_b1, indent=2))

    # ---------------- Batch 2 ----------------
    n_payments_total = len(t["payments"])
    b2_parts = {name: [] for name in RAW_FILES}
    counts = {"delayed_payments": len(pay_held), "duplicates": {}, "orphan_payments": 0, "invalid": {}}

    # delayed payments
    b2_parts["payments"].append(pay_held)

    # replayed duplicates: copies of rows already sent in Batch 1
    for i, (name, df) in enumerate(b1.items()):
        dups = make_duplicates(df, dup_rate, seed + 10 + i)
        b2_parts[name].append(dups)
        counts["duplicates"][name] = len(dups)

    # orphan payments
    n_orphans = round(n_payments_total * orphan_rate)
    b2_parts["payments"].append(make_orphans(t["payments"], n_orphans, existing_orders, rng))
    counts["orphan_payments"] = n_orphans

    # invalid rows (~2% of each table)
    for i, (name, df) in enumerate(b1.items()):
        n_bad = round(len(t[name]) * invalid_rate)
        bad = make_invalid(name, df, n_bad, rng, seed + 100 + i)
        counts["invalid"][name] = bad["_injected_reason"].value_counts().to_dict()
        b2_parts[name].append(bad.drop(columns="_injected_reason"))

    # shuffle each table so good and bad rows are mixed like a real feed
    files_b2 = []
    for i, (name, parts) in enumerate(b2_parts.items()):
        df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed + 200 + i)
        files_b2.append(write_table(df, out_dir, 2, name))

    manifest_b2 = {
        "batch_id": 2, "seed": seed, "created_at": created_at,
        "files": files_b2,
        "counts": counts,
        "totals": {
            "duplicates": sum(counts["duplicates"].values()),
            "invalid": sum(sum(v.values()) for v in counts["invalid"].values()),
        },
    }
    (out_dir / "batch_id=2" / "_manifest.json").write_text(json.dumps(manifest_b2, indent=2))

    # ---------------- Summary ----------------
    print(f"Batch 1 -> {out_dir / 'batch_id=1'}")
    for f in files_b1:
        print(f"   {f['file']:<55} {f['rows']:>8} rows")
    print(f"   payments held back: {len(pay_held)} rows across {len(held_orders)} orders")
    print(f"Batch 2 -> {out_dir / 'batch_id=2'}")
    for f in files_b2:
        print(f"   {f['file']:<55} {f['rows']:>8} rows")
    print(f"   delayed={len(pay_held)}  duplicates={manifest_b2['totals']['duplicates']}  "
          f"orphans={n_orphans}  invalid={manifest_b2['totals']['invalid']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ChronosLedger Batch 1 and Batch 2 from raw Olist CSVs")
    ap.add_argument("--raw", default="data/raw", type=Path, help="folder with the 4 raw Olist CSVs")
    ap.add_argument("--out", default="data/batches", type=Path, help="output folder for the batches")
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--hold-rate", default=0.10, type=float, help="share of orders whose payments are delayed")
    ap.add_argument("--dup-rate", default=0.05, type=float)
    ap.add_argument("--orphan-rate", default=0.01, type=float)
    ap.add_argument("--invalid-rate", default=0.02, type=float)
    a = ap.parse_args()
    build(a.raw, a.out, a.seed, a.hold_rate, a.dup_rate, a.orphan_rate, a.invalid_rate)


if __name__ == "__main__":
    main()
