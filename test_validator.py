"""Portable smoke check for the built-in SatQuery observation."""
from processing.workflows import decode_observation, demo_observations, png_bytes


def main():
    original, _ = demo_observations()
    checked = decode_observation("synthetic.png", png_bytes(original.image))
    if checked.image.size != (96, 96):
        raise SystemExit("Unexpected synthetic observation dimensions")
    print("Synthetic observation accepted (96 × 96 RGB PNG)")


if __name__ == "__main__":
    main()
