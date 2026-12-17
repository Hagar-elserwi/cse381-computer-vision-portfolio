"""
Project 4: Coin Counter - the program you run.

WHAT IT DOES
  It counts the coins in a photo. If you also tell it the real size of a
  reference disc in the photo, it measures each coin in millimetres, names it
  and adds up the money.

HOW TO RUN
  python main.py                                   (the first photo in dataset/)
  python main.py --image dataset/one_pound_coins.webp   (a photo you choose)
  python main.py --each 1                          (all coins are worth 1: total = count x 1)
  python main.py --image dataset/coins.jpg --ref-mm 40
        (the LARGEST circle is a paper disc of 40 mm; coins are then measured)
"""

import argparse
import glob
import os

import cv2

from coin_utils import COINS, draw_results, find_circles, measure_coins


# ==============================================================================
# FIND THE PHOTO, COUNT THE COINS, SAVE THE RESULT
# ==============================================================================
def run(args):
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot open the photo: {args.image}")

    # a reference disc is bigger than the coins, so allow bigger circles when one is used
    circles = find_circles(image, max_radius=0.22 if args.ref_mm else 0.14)
    reference, coins = measure_coins(image, circles, args.ref_mm, args.color)
    if not coins:
        raise SystemExit("No coins found. Use a plain background, even light, camera straight above.")

    os.makedirs(args.output, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.output, f"{name}_coins.jpg")
    cv2.imwrite(out_path, draw_results(image, reference, coins))

    print(f"Coins found: {len(coins)}")
    if args.each is not None:
        print(f"Total if every coin is worth {args.each:g}: {len(coins) * args.each:g}")
    if args.ref_mm is None:
        print("Sizes (pixels across): " + ", ".join(f"{c['number']}: {c['diameter_px']:.0f}" for c in coins))
        print("(Give --ref-mm to measure in millimetres and add up the value.)")
    else:
        for coin_name in [*COINS, "unknown"]:
            count = sum(c["name"] == coin_name for c in coins)
            if count:
                print(f"  {coin_name:12s}: {count}")
        print(f"Total value: {sum(c['value'] for c in coins):.2f} EGP")
        if args.expected_total is not None:
            print(f"Total value error: {abs(sum(c['value'] for c in coins) - args.expected_total):.2f} EGP")
    if args.expected_count is not None:
        print(f"Count error: {abs(len(coins) - args.expected_count)}")
    print(f"Result saved: {out_path}")


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coin counter")
    parser.add_argument("--image", help="the coin photo (default: the first photo in dataset/)")
    parser.add_argument("--ref-mm", type=float,
                        help="real diameter (mm) of a reference disc. The LARGEST circle is used as it")
    parser.add_argument("--each", type=float,
                        help="value of one coin, if they are all the same (total = count x value)")
    parser.add_argument("--color", action="store_true", help="use the two-metal color check (with --ref-mm)")
    parser.add_argument("--expected-count", type=int, help="true number of coins, to see the error")
    parser.add_argument("--expected-total", type=float, help="true total value in EGP, to see the error")
    parser.add_argument("--output", default="output", help="folder for the result")
    args = parser.parse_args()

    if not args.image:
        photos = sorted(glob.glob("dataset/*.png") + glob.glob("dataset/*.jpg") +
                        glob.glob("dataset/*.jpeg") + glob.glob("dataset/*.webp"))
        if not photos:
            parser.error("no photo in dataset/. Put a coin photo there or use --image")
        args.image = photos[0]
        print(f"No --image given, so using {args.image}\n")
    run(args)
