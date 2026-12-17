# Project 4 — Coin Counter & Sorter

A program that counts the coins in an overhead photo, even when the coins look different from each
other. The count needs no reference object. Given the real size of one reference disc in the photo, it
also measures each coin in millimetres, names it from a table of known coins (set up for Egyptian
coins) and adds up the value. When all coins are worth the same, the total is the count times that value.

![demo](samples/demo_output.jpg)
*A real photo of 15 commemorative Egyptian 1-pound coins with different designs, touching each other.
All 15 are found and numbered.*

## The big idea
A coin is a circle, so finding every circle gives the count. A photo contains only pixels, not
millimetres. To know a coin's real size, one object of known size (for example a paper disc) must be
in the same photo. It converts pixels to millimetres, and the size identifies the coin.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Smooth | Blurs the photo so the engraving on a coin becomes one round shape and not thousands of tiny edges | Gaussian blur |
| 2. Circles | Every edge pixel "votes" for the circle centers and radii it could belong to; places with many votes are circles | Hough circles (`HoughCircles`) |
| 3. Clean up | Drops any circle whose center lies inside a bigger circle (a false circle found on a coin's pattern or across two coins) | simple geometry |
| 4. Count | The number of circles left is the number of coins | — |
| 5. Scale (optional, `--ref-mm`) | The largest circle is a reference disc of known size, which gives pixels per millimetre | simple ratio |
| 6. Name (optional) | Each coin's size in mm is matched to the closest coin in the table; more than 1.5 mm away means "unknown" | nearest match |
| 7. Color check (optional, `--color`) | Compares the color strength of a coin's middle with its outer ring, to detect two-metal coins | HSV color |


## Files
| File | What it is |
|---|---|
| `coin_utils.py` | The steps as functions, with the coin table |
| `main.py` | The program that is run |
| `requirements.txt` | The packages to install |
| `samples/` | The demo picture shown above |
| `dataset/` | Input coin photos |

## How to run
```bash
pip install -r requirements.txt
python main.py                                      # the first photo in dataset/
python main.py --image dataset/one_pound_coins.webp # a chosen photo
python main.py --each 1                             # all coins worth 1: total = count x 1
python main.py --image dataset/coins.jpg --ref-mm 40 --expected-count 7 --expected-total 4.25
```
The result is saved in `output/` as `<name>_coins.jpg`: every coin circled and numbered, with the count
at the top. Without `--ref-mm` the program prints each coin's size in pixels. With `--ref-mm` it prints
how many coins of each kind were found and the total value.

## Taking good photos
- Plain, contrasting background (gray, white or black cloth), even light, no hard shadows.
- Camera straight above the coins, so circles stay circles.
- Coins not touching, where possible.
- For values, a paper disc of known size (for example exactly 40 mm) goes in the photo. It must be
  larger than every coin, because the largest circle is taken as the reference.

## The coin table
`COINS` in `coin_utils.py` holds the sizes found in coin catalogs (UCoin, Numista and Wikipedia):

| Coin | Diameter | Metal |
|---|---|---|
| 1 pound (2005) | 25 mm | two metals (brass center, copper-nickel ring) |
| 50 piastres (2005) | 24.8 mm | brass |
| 5 piastres | 23 mm | copper-aluminium |

## Result
- Real photo of 15 touching 1-pound coins: 15 of 15 found (count error 0).
- Test picture with a 40 mm reference disc and 6 coins, run with `--color`: count error 0, total value error 0.00 EGP.

## Limitations
- Touching coins can merge or be missed, and a tilted camera turns circles into ellipses, which hurts size accuracy.
- Coins of nearly the same size (1–2 mm apart) cannot be told apart reliably; value needs a reference disc, which must be the largest circle.
- The settings were tuned on very few photos, so the result picture should always be checked.

## What I learned
Pixels mean nothing as a size until a reference object of known size converts them to millimetres.
Counting circles needs no reference at all, but naming coins does. Blurring first matters because
the engraving would otherwise create many false edges. Real coins differ by only a couple of
millimetres, so a level camera and a sharp photo are essential.

## Built with
Python · OpenCV · NumPy 
