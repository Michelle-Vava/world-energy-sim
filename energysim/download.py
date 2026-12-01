"""Download Our World in Data's energy table to data/raw/."""

import urllib.request

from energysim.data import RAW_PATH, RAW_URL


def main() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {RAW_URL}")
    urllib.request.urlretrieve(RAW_URL, RAW_PATH)
    size_mb = RAW_PATH.stat().st_size / 1_000_000
    print(f"Saved {RAW_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
