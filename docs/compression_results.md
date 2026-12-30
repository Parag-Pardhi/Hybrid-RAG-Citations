Context compression with hybrid retrieval, k=5. Tokens: tiktoken cl100k_base.

| Method | Median tokens | Tokens saved | Answer kept, original (43) | Answer kept, detail (25) | Answer kept, held-out (30) |
|---|---|---|---|---|---|
| No compression | 259 | 0% | 37 | 24 | 29 |
| Retrieve 2 chunks instead of 5 | 96 | 62% | 26 | 21 | 27 |
| Remove repeated sentences | 220 | 13% | 37 | 24 | 29 |
| Opening sentence only | 63 | 75% | 32 | 1 | 1 |
| Opening + best 2 | 146 | 41% | 37 | 16 | 24 |
| Top 1 whole, opening + best 1 of the rest (default) | 136 | 44% | 38 | 22 | 26 |
| Top 3 whole, opening of the rest | 164 | 34% | 38 | 24 | 28 |

Held-out questions only, default setting: 40% of tokens saved.

Answers retrieved but lost by the default setting: d03 (Which characters replace + and / in base64.urlsafe_b64encode?), d19 (Which modes can I open a zipfile.ZipFile with?), h10 (How many arguments does an argparse.Action consume if nargs is not set?), h14 (How are two argparse.Namespace objects compared?), h26 (How can I change the way shutil.move copies files?).
