# OCRia-nano-1 on a CPU, scored against ground truth

[OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1) is LlamaIndex's small OCR and layout model: seven tiny networks totalling 8.1M parameters, run through ONNX Runtime inside the open-source [LiteParse](https://github.com/run-llama/liteparse) parser. It needs no GPU and no API key.

This repo is one Jupyter notebook, [ocria_nano_demo.ipynb](ocria_nano_demo.ipynb), that measures what the model can and cannot do. The test documents are drawn by [make_samples.py](make_samples.py), so the correct text of every page is known and each result is a score, not an impression. Tesseract, the other OCR engine built into LiteParse, is run on the same pages for comparison.

## What the saved run found

These figures are the outputs stored in the notebook: one run on a 16-core Windows machine with LiteParse 2.21.4 and `ocria-nano` 1.0.0. They will differ on your hardware, and the documents are synthetic (see [Caveats](#caveats)).

**It is several times faster than Tesseract at similar accuracy.** Both engines read the same 250 dpi page image.

| Document | Words correct: OCRia-nano-1 | Words correct: Tesseract | ms per page: OCRia-nano-1 | ms per page: Tesseract |
|---|---|---|---|---|
| Clean render (`prose.png`) | 99.4% | 99.1% | 523 | 2,852 |
| Flatbed scan (`report.png`) | 99.0% | 99.5% | 537 | 2,004 |
| Flatbed scan (`invoice.png`) | 98.2% | 97.6% | 506 | 1,974 |
| Phone photo (`receipt.jpg`) | 98.4% | 93.4% | 307 | 953 |

On the 8-page scanned PDF, OCRia-nano-1 processed 2.1 pages per second with one worker and 4.6 with eight. Tesseract managed 0.4 and 2.0.

**It reads pages in any orientation.** Share of words read correctly on the report page:

| | 0° | 90° | 180° | 270° |
|---|---|---|---|---|
| OCRia-nano-1 | 99.0% | 97.9% | 96.9% | 98.5% |
| Tesseract | 99.5% | 0.0% | 0.0% | 99.5% |

**It tolerates noise and skew that stop Tesseract.** One clean page was damaged in six ways at four severities. The two harshest levels of each:

| Damage | Two harshest settings | OCRia-nano-1 | Tesseract |
|---|---|---|---|
| Out of focus | blur radius 3.5 / 4.5 px | 44% / 6% | 25% / 2% |
| Sensor noise | sigma 90 / 120 | 90% / 36% | 0% / 0% |
| JPEG compression | quality 5 / 2 | 98% / 93% | 97% / 93% |
| Low resolution | 55 / 45 dpi | 97% / 84% | 93% / 74% |
| Faded ink | 10% / 5% contrast | 98% / 92% | 99% / 99% |
| Skewed page | 10° / 15° | 98% / 93% | 0% / 0% |

**It handles 18 languages with no language setting.** A router picks a recognizer for each line. Ten of the 18 test sentences came back without a single character error, and mean character accuracy was 97.3%. Korean was the weakest at 76.9%, mostly from lost word spacing.

**It returns structure, not just text.** Each line has a bounding box and a confidence score, and the layout pass labels headings, paragraphs, lists and tables. On the invoice, 22 of the 24 line-item values were read directly, and the line amounts, subtotal, shipping and tax all reconciled with the printed total.

**It only runs where needed.** On a PDF that mixes digital and scanned pages, LiteParse read the digital pages from their text layer and sent only the scanned ones to OCR: 0.55 s for the whole file.

### Where it fell short

- **Lone characters get missed.** Three single-digit cells on the invoice were never detected. Two quantities had to be recovered as amount ÷ unit price.
- **Spaces go missing now and then.** "Ice-off occurred" came back as "Ice-offoccurred".
- **Markdown heading levels are inconsistent.** Four same-sized section headings rendered as `####`, `##`, `###` and `####`. The layout blocks label all four as level 2, so use those for an outline.
- **Tables can absorb their neighbours.** The invoice's totals block was merged into the line-item table as extra rows.
- **It is not more accurate than Tesseract on clean Latin text**, and Tesseract held up better on very faint ink.
- **Extra workers stop helping early.** Going from 4 to 8 workers raised throughput only from 4.3 to 4.6 pages per second.

The notebook does not test charts, handwriting, complex tables or scanned maths. [LlamaIndex's announcement](https://www.llamaindex.ai/blog/introducing-ocria-nano-1) points to the larger OCRia-1 model for those.

## Run it yourself

Python 3.12 produced the saved outputs.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install liteparse pillow numpy matplotlib pandas jinja2 rapidfuzz jupyter
jupyter notebook ocria_nano_demo.ipynb
```

Run the cells top to bottom. The first run downloads the model weights and ONNX Runtime once and verifies their checksums; the model package is 47.8 MB on disk. LiteParse also fetches Tesseract's English data file the first time Tesseract is used. After that, nothing needs the network.

To parse a file of your own:

```python
from liteparse import LiteParse

result = LiteParse(ocr_backend="ocria-nano", output_format="markdown").parse("path/to/scan.pdf")
print(result.text)
```

## What the notebook covers

| | Section | What it shows |
|---|---|---|
| 1 | Three lines of code | A scanned page in, text out |
| 2 | X-ray | Line and word boxes, confidence scores, layout blocks, Markdown output |
| 3 | Table to DataFrame | An invoice table extracted and checked against its own totals |
| 4 | Eighteen languages | A recognizer picked per line, with no language setting |
| 5 | Stress test | Rotation, blur, noise, compression, low resolution, fading, skew |
| 6 | Speed | Per-page latency and multi-core throughput |
| 7 | Pipeline patterns | OCR only the pages that need it; search inside scans |
| 8 | Limits | Where the model fell short, and what its licence allows |

## Sample documents

The files in [samples/](samples/) are committed, so the notebook runs as cloned. Each is rendered with Pillow from text written for this demo, then passed through a simulated scanner or phone camera.

| File | Contents | Used for |
|---|---|---|
| `report.png` | Headings, lists and a table | Layout and Markdown output, rotation test |
| `invoice.png` | Ruled line-item table with totals | Table extraction and audit |
| `polyglot.png` | One sentence in each of 18 languages | Script routing |
| `receipt.jpg` | Phone photo of a till receipt | Speed and accuracy scoreboard |
| `prose.png` | Clean single-column text | Base image for the stress test |
| `scanned_8p.pdf` | 8 image-only pages | Throughput, search inside scans |
| `mixed.pdf` | 2 digital pages and 2 scanned pages | Routing pages to OCR |
| `truth.json` | Correct text for all of the above | Scoring |

To regenerate them:

```bash
pip install python-bidi arabic-reshaper   # needed only for the Hebrew and Arabic lines
python make_samples.py                    # writes ./samples/
```

A line of the multilingual page is skipped if no font for its script is installed. Regenerated files may therefore differ from the committed ones, which changes the scores.

## Caveats

- **The documents are synthetic.** They are rendered from fonts and then degraded. That makes exact scoring possible, but real scans are messier. Treat the results as a controlled comparison, not a benchmark. The [model card](https://huggingface.co/llamaindex/OCRia-nano-1) reports results on public benchmarks.
- **Tesseract runs with default settings**, as LiteParse integrates it, with the English model only. A tuned setup with orientation detection would narrow the rotation and skew gaps.
- **Each timing is a single run after a warm-up.** Laptop timings drift by tens of percent, so compare the engines and ignore the last digit.
- **`LiteParse.get_config()` raises `AttributeError` in LiteParse 2.21.4.** The notebook passes `dpi` explicitly for that reason.

## Licence

LiteParse is Apache-2.0. The OCRia-nano-1 weights are licensed separately: `models.pull` prints the terms and saves them as `LICENSE` beside the weights. The model card describes them as free for research, evaluation and personal use, and for commercial use below a revenue and funding threshold. Read the licence file itself before building a product on the model.
