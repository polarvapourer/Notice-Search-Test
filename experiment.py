# @Author: Ibrahim Bashir
# @Date: 26 November 2026
# @Version: 1.0.0
# This program tests whether a local AI search model ranks an accurate rewrite above a nearly identical notice containing one wrong fact.

import csv
import json
import sys
from http.client import HTTPConnection, HTTPException
from io import StringIO
from pathlib import Path
from statistics import mean

# Use the CSV beside this script, even if the project folder is moved.
DATA_FILE = Path(__file__).with_name("notices.csv")
MODEL = "all-minilm:22m"
MAX_CSV_BYTES = 1024 * 1024
MAX_NOTICES = 1000
MAX_REPLY_BYTES = 256 * 1024


def display(text):
    """Show control characters literally so notice text stays on its own line."""
    return "".join(ch if ch.isprintable() else ascii(ch)[1:-1] for ch in text)


def embed(sentences):
    """Ask local Ollama to turn each sentence into a list of numbers."""
    # Ollama accepts JSON. The order of the sentences matters because
    # we use that same order to identify the three results.
    body = json.dumps({
        "model": MODEL,
        "input": sentences,
        "truncate": False,
    })

    # 127.0.0.1 means this computer. The text goes to your local Ollama app.
    connection = HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        connection.request(
            "POST",
            "/api/embed",
            body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()

        if response.status != 200:
            raise ValueError(
                f"Ollama returned HTTP {response.status}. "
                f"Check that {MODEL} appears in 'ollama list'."
            )

        data = response.read(MAX_REPLY_BYTES + 1)
        if len(data) > MAX_REPLY_BYTES:
            raise ValueError("Ollama's reply exceeds the size limit.")
        try:
            reply = json.loads(data)
        except RecursionError as error:
            raise ValueError("Ollama's JSON reply is nested too deeply.") from error
    finally:
        connection.close()

    vectors = reply.get("embeddings") if isinstance(reply, dict) else None
    if not isinstance(vectors, list) or len(vectors) != len(sentences):
        raise ValueError("Ollama returned a different number of vectors than sentences.")
    for vector in vectors:
        if not isinstance(vector, list) or not vector or len(vector) != len(vectors[0]):
            raise ValueError("Ollama returned inconsistent embedding dimensions.")
        # Components of a unit vector lie in [-1, 1], allowing rounding error.
        if any(type(x) not in (int, float) or not -1.000001 <= x <= 1.000001 for x in vector):
            raise ValueError("Ollama returned an invalid embedding component.")

    return vectors


def similarity(first, second):
    """Give two sentence vectors a similarity score. Higher means closer."""
    # Ollama gives us vectors of length one. For these vectors, multiply
    # the numbers in matching positions and add them to get cosine similarity.
    return sum(a * b for a, b in zip(first, second, strict=True))


def main():
    # DictReader lets us read a column by name, such as row["original"].
    with DATA_FILE.open("rb") as source:
        data = source.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        raise ValueError("The notices CSV exceeds 1 MiB.")
    notices = []
    for row in csv.DictReader(StringIO(data.decode("utf-8-sig"), newline="")):
        if len(notices) == MAX_NOTICES:
            raise ValueError(f"The notices CSV exceeds {MAX_NOTICES} rows.")
        if any(row.get(key) is None for key in ("topic", "original", "accurate", "changed")):
            raise ValueError("Each notice needs topic, original, accurate and changed fields.")
        notices.append(row)

    if not notices:
        raise ValueError("Add at least one notice below the CSV header.")

    accurate_wins = 0
    ties = 0
    margins = []
    wrong_winners = []

    for row in notices:
        original, accurate, changed = embed(
            [row["original"], row["accurate"], row["changed"]]
        )

        # Score both candidates against the same original sentence.
        accurate_score = similarity(original, accurate)
        changed_score = similarity(original, changed)

        # A positive margin favours the accurate rewrite.
        # A negative margin favours the notice with the changed fact.
        margin = accurate_score - changed_score
        margins.append(margin)

        # Treat a difference of one millionth or less as a tie.
        # Use the full scores for this decision, then round them for display.
        if abs(margin) <= 0.000001:
            winner = "tie"
            ties += 1
        elif margin > 0:
            winner = "accurate first"
            accurate_wins += 1
        else:
            winner = "changed first"
            wrong_winners.append(row)

        print(
            f"{display(row['topic']):12}  accurate {accurate_score:.5f}  "
            f"changed {changed_score:.5f}  {winner}"
        )

    print(f"\nAccurate first: {accurate_wins}/{len(notices)}")
    print(f"Changed first: {len(wrong_winners)}")
    print(f"Ties: {ties}")
    print(f"Mean score margin: {mean(margins):+.5f}")

    # Keep the wording of each wrong winner so a reader can inspect the mistake.
    print("\nWrong winners:")
    if not wrong_winners:
        print("None.")

    for row in wrong_winners:
        print(f"\n{display(row['topic'])}")
        print("  Original:     ", display(row["original"]))
        print("  Ranked first: ", display(row["changed"]))
        print("  Accurate text:", display(row["accurate"]))


# Run the experiment when this file is started from the terminal.
if __name__ == "__main__":
    # An exit code of 0 means the experiment finished successfully.
    exit_code = 0

    try:
        main()
    except (OSError, HTTPException, csv.Error, ValueError) as error:
        print(f"\nCould not finish the experiment: {display(str(error))}", file=sys.stderr)
        exit_code = 1

    # When someone opens the packaged app, give them time to read the
    # results or error message. Running the .py file still works as before.
    if getattr(sys, "frozen", False) and sys.stdin.isatty():
        input("\nPress Enter to close Notice Search Test...")

    sys.exit(exit_code)
