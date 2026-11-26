# Notice Search Test

If a workshop takes place in room 214, which search result should come first? One notice says “Go to room 214 for the workshop.” Another copies the original wording almost exactly but sends the reader to room 241.

I built this small Python experiment to see which version a local embedding model would rank higher.

[Download NoticeSearchTest.exe for Windows (v1.0.0)](https://github.com/polarvapourer/Notice-Search-Test/releases/download/v1.0.0/NoticeSearchTest.exe) · [Latest release and notes](https://github.com/polarvapourer/Notice-Search-Test/releases/latest)

## Run on Windows

The executable includes Python and all ten test notices. You’ll need Ollama on your computer to run the embedding model.

1. Install and open [Ollama for Windows](https://ollama.com/download/windows).
2. Open PowerShell and download the model once:

   ```powershell
   ollama pull all-minilm:22m
   ```

3. With Ollama running, double-click `NoticeSearchTest.exe`.
4. Read the scores and the list of notices that ranked first despite having a wrong detail. Press **Enter** when you’re ready to close the window.

## How it works

Each row in `notices.csv` contains an original notice, an accurate rewrite and a near-copy with one changed detail. The changes include room numbers, dates, units and conditions.

The script sends the three sentences to `all-minilm:22m` through Ollama on the same computer. The model converts each sentence into a list of numbers called an *embedding*. The script uses cosine similarity to compare each candidate with the original. The candidate with the higher score ranks first.

For each notice, the program prints both scores. It then lists the exact wording of every incorrect result that came first, so you can inspect the mistakes yourself.

## Results

I ran the experiment on a ThinkPad T14 Gen 2 with an 11th-generation Intel Core i7 and 32 GB of RAM.

| Outcome | Result |
|---|---:|
| Accurate rewrite ranked first | 0 of 10 |
| Notice with the changed fact ranked first | 10 of 10 |
| Ties | 0 |
| Mean score margin (accurate minus changed) | −0.11459 |

The largest gap came from changing **“at most two designs”** to **“at least two designs.”** The accurate rewrite scored **0.77408**. The notice with the reversed rule scored **0.98575**. A team submitting three designs would satisfy the second instruction and break the original rule.

These ten examples were deliberately constructed. They show which changes the model overlooked in this dataset. A larger and more varied test would be needed to estimate how often that happens in everyday searches.

## Run from source

You can also run the script with **Python 3.10 or later** and **Ollama**. The script uses Python’s standard library.

1. Download or clone this repository and open a terminal in the project folder.
2. Start Ollama and run `ollama pull all-minilm:22m` if you haven’t already downloaded the model.
3. Run the command for your operating system:

   **Windows**

   ```powershell
   py experiment.py
   ```

   **macOS or Linux**

   ```sh
   python3 experiment.py
   ```

To try your own example, add a row to `notices.csv` and run the script again. The Windows executable uses the copy of the dataset bundled with its release.

The source version accepts up to 1,000 notices in a UTF-8 CSV of up to 1 MiB. It sends the three notice texts to whichever process is listening on `127.0.0.1:11434`. Start your trusted Ollama instance before using private text. The CLI limits each embedding reply to 256 KiB and displays control characters as escapes.

## Project files

| File | Purpose |
|---|---|
| `experiment.py` | Runs the comparisons and prints the results. |
| `notices.csv` | Contains the ten fictional notices and their two candidates. |
| `NoticeSearchTest.ico` | Custom icon used for the Windows executable. |

## Reference

Adeola, M. (2026) ‘Focus On Facts: Stylistically Invariant and Factually Sensitive Text Embeddings’. *arXiv* preprint. https://arxiv.org/abs/2611.33250

I borrowed the paper’s comparison between an accurate rewrite and a near-copy with one altered fact. This project uses its own notices and the `all-minilm:22m` model.
