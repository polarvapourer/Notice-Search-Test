# Notice Search Test

If a workshop takes place in room 214, which search result should come first? One notice says “Go to room 214 for the workshop.” Another copies the original wording almost exactly but sends the reader to room 241.

I built this small Python experiment to see which version a local embedding model would rank higher.

## How it works

The dataset contains ten fictional notices. Each has an accurate rewrite and a near-copy with one changed detail, such as a date, room number, unit or condition.

The Python script sends the three sentences to `all-minilm:22m` through Ollama on the same computer. It calculates cosine similarity between the original and each candidate, then prints which one ranked first. At the end, it lists the wording of every wrong winner so you can inspect the mistakes.

## Results

I ran the experiment on a ThinkPad T14 Gen 2 with an 11th-generation Intel Core i7 and 32 GB of RAM.

| Outcome | Result |
|---|---:|
| Accurate rewrite ranked first | 0 of 10 |
| Notice with the changed fact ranked first | 10 of 10 |
| Ties | 0 |
| Mean score margin (accurate minus changed) | −0.11459 |

The largest gap came from changing “at most two designs” to “at least two designs.” The accurate rewrite scored 0.77408. The notice with the reversed rule scored 0.98575. A team submitting three designs would satisfy one instruction and break the other.

These results describe ten deliberately constructed examples. They show the mistakes someone could encounter with these notices. A larger and more varied dataset would be needed to estimate how often this happens in everyday searches.

## Run it locally

You need Python 3.10 or later and Ollama. The script uses Python’s standard library.

1. Download or clone this repository and open a terminal in its folder.
2. Start Ollama and download the embedding model:

   ```sh
   ollama pull all-minilm:22m
   ```

3. Run the experiment. On Windows:

   ```powershell
   py experiment.py
   ```

   On macOS or Linux:

   ```sh
   python3 experiment.py
   ```

The terminal shows both similarity scores for each notice, followed by the totals and the wrong winners.

## Project files

- `experiment.py` runs the comparisons and prints the results.
- `notices.csv` contains the ten fictional test cases.

## Reference

Adeola, M. (2026) ‘Focus On Facts: Stylistically Invariant and Factually Sensitive Text Embeddings’. arXiv preprint. https://arxiv.org/abs/2611.33250

I borrowed the paper’s comparison between an accurate rewrite and a factually altered near-copy. This project uses its own notices and the `all-minilm:22m` model.