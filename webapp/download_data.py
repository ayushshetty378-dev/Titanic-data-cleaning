from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
DEST = DATA_DIR / "train.csv"

if DEST.exists():
    print(f"Dataset already exists: {DEST}")
else:
    print("Downloading Titanic dataset...")
    urlretrieve(URL, DEST)
    print(f"Saved dataset to: {DEST}")
