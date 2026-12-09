"""Download the IBM sample dataset used for local training."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen


URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "src/data/raw/telco_churn_raw.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="replace an existing file")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"Dataset already exists: {args.output}")
        return
    with urlopen(URL, timeout=30) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Dataset checksum changed: {digest}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    print(f"Saved {args.output} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
