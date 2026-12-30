Context compression with hybrid retrieval, k=5. Tokens: tiktoken cl100k_base.

| Method | Median tokens | Tokens saved | Answer kept, original (43) | Answer kept, detail (25) |
|---|---|---|---|---|
| No compression | 265 | 0% | 37 | 24 |
| Retrieve 2 chunks instead of 5 | 92 | 63% | 26 | 21 |
| Remove repeated sentences | 215 | 14% | 37 | 24 |
| Opening sentence only | 58 | 76% | 32 | 1 |
| Opening + best 2 | 136 | 44% | 37 | 16 |
| Top 1 whole, opening + best 1 of the rest (default) | 129 | 46% | 38 | 22 |
| Top 3 whole, opening of the rest | 158 | 35% | 38 | 24 |

Answers retrieved but lost by the default setting: d03 (Which characters replace + and / in base64.urlsafe_b64encode?), d19 (Which modes can I open a zipfile.ZipFile with?).
