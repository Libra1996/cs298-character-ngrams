"""Timestamp handling for the February 14 CSE-CIC-IDS2018 CSV.

The CSV omits AM/PM.  UNB's schedule places SSH-Bruteforce at 14:01--15:31,
while the file records those rows as 02:xx--03:xx.  Hours 01--07 therefore
belong to the afternoon and must be shifted by 12 hours.
"""
import pandas as pd


def parse_ids2018_timestamp(values):
    """Parse the CSV clock and restore 24-hour timestamps."""
    ts = pd.to_datetime(values, dayfirst=True, errors="coerce")
    afternoon = ts.dt.hour.between(1, 7)
    return ts + pd.to_timedelta(afternoon.astype(int) * 12, unit="h")


def displayed_hour(values):
    """Return the hour printed in the source CSV, before AM/PM restoration."""
    return pd.to_datetime(values, dayfirst=True, errors="coerce").dt.hour
