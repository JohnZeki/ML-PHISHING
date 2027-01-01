# ML-PHISHING

Checks whether a URL looks like a phishing website, using a Random Forest trained on
[Grega Vrbančič's phishing dataset](https://github.com/GregaVrbancic/Phishing-Dataset)
(88,647 labelled examples). It started in 2024 as a university project at FIIT STU Bratislava.
The original report, in Slovak, is the PDF in this repository.

## Run it

Needs Python 3.9 or later.

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\activate
pip install -r requirements.txt

python train.py                 # trains the model and prints the results below
python app.py https://example.com
python app.py                   # starts the API: POST /predict {"url": "https://example.com"}
python -m unittest              # runs the tests
```

## Results

The test set is a held-out 20%, after removing duplicate rows.

| Model | Accuracy | Precision | Recall |
| --- | --- | --- | --- |
| All 111 dataset features | 96.7% | 95.3% | 95.1% |
| **URL-only features (what `app.py` uses)** | **93.7%** | **91.8%** | **90.0%** |
| One rule: "has a path" means phishing | 86.6% | 73.1% | 97.4% |

The dataset also holds features such as domain age and DNS records, which need live lookups.
`app.py` uses only what it can work out from the URL itself.

## What the headline number hides

In this dataset about 81% of legitimate URLs are bare domains with no path, against about 2% of
phishing URLs. A single rule that looks for a path already gets 86.6%.

On the test URLs that do have a path, the URL-only model falls to 88.3% accuracy, while always
answering "phishing" gets 73.1%. In practice it can flag ordinary deep links: it currently marks
this repository's own address as phishing. Treat it as a study project, not as protection.

## History

- **2024:** original model and report. The command-line check did not work, because it passed 6
  features to a model trained on 111.
- **2027:** feature extraction, evaluation, tests and this README rebuilt with Claude Code.

## License

Apache 2.0
