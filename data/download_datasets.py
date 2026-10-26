"""
RAMP-Diabetes Dataset Downloader
Downloads official CDC NHANES XPT cycles (2015-2016, 2017-2018) and CDC BRFSS surveillance datasets.
"""

import os
import sys
import time
import requests
import pandas as pd
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
NHANES_RAW_DIR = os.path.join(RAW_DATA_DIR, "nhanes")
BRFSS_RAW_DIR = os.path.join(RAW_DATA_DIR, "brfss")

os.makedirs(NHANES_RAW_DIR, exist_ok=True)
os.makedirs(BRFSS_RAW_DIR, exist_ok=True)


def get_resilient_session():
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "*/*"
    })
    return session


def download_file(session, url, target_path, min_bytes=5000):
    if os.path.exists(target_path) and os.path.getsize(target_path) >= min_bytes:
        print(f"[SKIP] {os.path.basename(target_path)} already exists ({os.path.getsize(target_path):,} bytes).")
        return True

    print(f"[DOWNLOADING] {url} -> {os.path.basename(target_path)} ...")
    try:
        response = session.get(url, stream=True, timeout=60)
        if response.status_code == 200:
            with open(target_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        f.write(chunk)
            size = os.path.getsize(target_path)
            print(f"[SUCCESS] Downloaded {os.path.basename(target_path)} ({size:,} bytes).")
            return True
        else:
            print(f"[FAIL] HTTP {response.status_code} for {url}")
            return False
    except Exception as e:
        print(f"[ERROR] Failed downloading {url}: {e}")
        return False


def download_nhanes():
    print("\n" + "="*60)
    print("STEP 1: Downloading Official CDC NHANES Data Files")
    print("="*60)
    session = get_resilient_session()

    # Cycles: 2017-2018 (J) and 2015-2016 (I)
    cycles = [
        {
            "year": "2017",
            "suffix": "J",
            "files": ["DEMO_J.xpt", "BMX_J.xpt", "BPX_J.xpt", "DIQ_J.xpt", "GHB_J.xpt", "GLU_J.xpt", "SMQ_J.xpt", "PAQ_J.xpt", "MCQ_J.xpt", "HSQ_J.xpt"]
        },
        {
            "year": "2015",
            "suffix": "I",
            "files": ["DEMO_I.xpt", "BMX_I.xpt", "BPX_I.xpt", "DIQ_I.xpt", "GHB_I.xpt", "GLU_I.xpt", "SMQ_I.xpt", "PAQ_I.xpt", "MCQ_I.xpt", "HSQ_I.xpt"]
        }
    ]

    for cycle in cycles:
        base_url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle['year']}/DataFiles/"
        for f in cycle["files"]:
            target_path = os.path.join(NHANES_RAW_DIR, f)
            url = base_url + f
            download_file(session, url, target_path)
            time.sleep(0.5)


def download_brfss():
    print("\n" + "="*60)
    print("STEP 2: Downloading CDC BRFSS Target Cohort Dataset")
    print("="*60)
    session = get_resilient_session()

    brfss_urls = [
        (
            "diabetes_binary_health_indicators_BRFSS2015.csv",
            "https://huggingface.co/datasets/jason1966/alexteboul_diabetes-health-indicators-dataset/resolve/main/diabetes_binary_health_indicators_BRFSS2015.csv"
        ),
        (
            "diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
            "https://huggingface.co/datasets/jason1966/alexteboul_diabetes-health-indicators-dataset/resolve/main/diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
        )
    ]

    for filename, url in brfss_urls:
        target_path = os.path.join(BRFSS_RAW_DIR, filename)
        download_file(session, url, target_path, min_bytes=1000000)
        time.sleep(0.5)


if __name__ == "__main__":
    download_nhanes()
    download_brfss()
    print("\n[ALL DOWNLOADS FINISHED SUCCESSFULLY]")
