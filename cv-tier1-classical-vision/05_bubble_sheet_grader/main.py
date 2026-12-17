"""
Project 5: Bubble-Sheet Grader - the program you run.

WHAT IT DOES
  It grades photos of filled answer sheets: it flattens each sheet, reads the
  marked bubbles, compares them with the answer key, and writes the scores.

HOW TO RUN
  python main.py --make-template          (makes the blank sheet to print)
  python main.py                          (grades the photos in dataset/sheets with dataset/answer_key.txt)
  python main.py --truth dataset/truth.csv   (also measures the reading accuracy)

THE ANSWER KEY (dataset/answer_key.txt) is one line with 20 letters, for example
  ABCDABCDABCDABCDABCD
"""

import argparse
import csv
import glob
import os

import cv2
import numpy as np

from grader_utils import (OPTIONS, QUESTIONS, draw_graded_sheet, facility, fill_ratios,
                          flatten_sheet, make_template, read_answers)

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.webp")


# ==============================================================================
# THE PRINTABLE SHEET
# ==============================================================================
def save_template(output_folder):
    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, "answer_sheet.png")
    cv2.imwrite(path, make_template())
    print(f"Blank sheet saved: {path}")
    print("Print it at full page size, then photograph each filled sheet with all 4 black squares visible.")


# ==============================================================================
# GRADE A FOLDER OF SHEETS
# ==============================================================================
def grade_folder(args):
    # the answer key: 20 letters A-D
    if not os.path.exists(args.key):
        raise SystemExit(f"Answer key not found: {args.key}\n"
                         f"Create it as one line of {QUESTIONS} letters, for example ABCDABCDABCDABCDABCD")
    with open(args.key) as file:
        key = [c for c in file.read().upper() if c in OPTIONS]
    if len(key) != QUESTIONS:
        raise SystemExit(f"The answer key must contain exactly {QUESTIONS} letters (A-D), found {len(key)}.")

    paths = sorted(path for pattern in PHOTO_TYPES
                   for path in glob.glob(os.path.join(args.input, pattern)))
    if not paths:
        raise SystemExit(f"No photos in '{args.input}'. Put the photos of the filled sheets there.")
    os.makedirs(args.output, exist_ok=True)

    rows, graded, failed = [], {}, []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        image = cv2.imread(path)
        flat = None if image is None else flatten_sheet(image)
        if flat is None:                                   # the 4 squares were not all found
            failed.append(name)
            continue

        answers = read_answers(fill_ratios(flat))
        graded[name] = answers
        score = sum(a == k for a, k in zip(answers, key))
        review = [str(q + 1) for q, a in enumerate(answers) if a == "REVIEW"]
        rows.append([name, score, " ".join(review), *answers])
        cv2.imwrite(os.path.join(args.output, f"{name}_graded.jpg"),
                    draw_graded_sheet(flat, answers, key))
        note = f"  (check questions {', '.join(review)})" if review else ""
        print(f"{name}: {score}/{QUESTIONS}{note}")

    if failed:
        print(f"\nCould not read (all 4 black squares must be visible): {', '.join(failed)}")
    if not graded:
        raise SystemExit("No sheet could be graded.")

    # Reports: one line per student, and how hard each question was
    header = ["student", "score", "needs_review", *[f"q{i + 1}" for i in range(QUESTIONS)]]
    with open(os.path.join(args.output, "scores.csv"), "w", newline="") as file:
        csv.writer(file).writerows([header, *rows])
    values = facility(list(graded.values()), key)
    with open(os.path.join(args.output, "item_analysis.csv"), "w", newline="") as file:
        csv.writer(file).writerows([["question", "facility"],
                                    *[[i + 1, round(v, 3)] for i, v in enumerate(values)]])
    print(f"\nSheets graded: {len(graded)}")
    print(f"Hardest question: {int(np.argmin(values)) + 1} ({min(values):.0%} answered it correctly)")

    # Optional: compare with answers a person read by eye
    if args.truth:
        with open(args.truth, newline="") as file:
            truth = {r["student"]: [r[f"q{i + 1}"] for i in range(QUESTIONS)]
                     for r in csv.DictReader(file)}
        checks = [a == t for name, answers in graded.items() if name in truth
                  for a, t in zip(answers, truth[name])]
        if checks:
            print(f"Reading accuracy: {np.mean(checks):.1%} of {len(checks)} answers match the manual reading")


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bubble-sheet grader")
    parser.add_argument("--input", default="dataset/sheets", help="folder with photos of the filled sheets")
    parser.add_argument("--key", default="dataset/answer_key.txt", help="file with the 20 correct letters")
    parser.add_argument("--truth", help="optional CSV (student,q1..q20) with answers read by a person")
    parser.add_argument("--output", default="output", help="folder for the results")
    parser.add_argument("--make-template", action="store_true", help="make the blank sheet to print")
    args = parser.parse_args()

    if args.make_template:
        save_template("template")
    else:
        grade_folder(args)
