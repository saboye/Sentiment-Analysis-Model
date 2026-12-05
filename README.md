<h1 align="center">Sentiment Analysis App</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Sentiment%20Analysis-brightgreen?style=for-the-badge" alt="Sentiment Analysis">
  <img src="https://img.shields.io/badge/Framework-Flask-blue?style=for-the-badge&logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Testing-Playwright-2EAD33?style=for-the-badge&logo=playwright&logoColor=white" alt="Playwright">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License">
</p>

A lightweight web application that classifies text into **Positive** or **Negative** sentiment using a pre-trained **TF-IDF Vectorizer** and **Logistic Regression** model served with **Flask**.

---

## Features

- **Real-time Sentiment Classification**: Classifies submitted text as Positive (`😊`) or Negative (`😞`).
- **Clean, Responsive UI**: Modern frosted-card layout with live character count, quick sample inputs, and mobile support.
- **Automated Test Suites**:
  - **22 Python unit & integration tests** (`unittest` / `pytest`) covering model artifacts, routes, mocked predictions, edge cases, and XSS escaping.
  - **13 Playwright E2E tests** (CommonJS) covering UI rendering, HTML5 validation, predictions, clear behavior, security, and responsive layout.

---

## Project Structure

```text
.
├── app.py                     # Flask application & inference route
├── model.pkl                  # Pre-trained Logistic Regression model
├── tfidf.pkl                  # Pre-trained TF-IDF vectorizer
├── requirements.txt           # Python dependencies
├── package.json               # Node scripts & Playwright devDependency
├── playwright.config.js       # Playwright CommonJS configuration
├── templates/
│   └── index.html             # Frontend UI
├── static/
│   └── background-color.jpg   # Background image asset
└── tests/
    ├── test_app.py            # Python unit & integration tests
    └── e2e/
        └── sentiment.spec.js  # Playwright E2E tests
```

---

## Prerequisites

- **Python 3.10+**
- **Node.js 18+** and **npm** (only required for Playwright E2E tests)

---

## Setup & Running Locally

1. **Clone the repository and enter the project directory:**

   ```bash
   git clone https://github.com/saboye/Sentiment-Analysis-Model-.git
   cd Sentiment-Analysis-Model-
   ```

2. **Create a virtual environment and install Python dependencies:**

   **Windows (PowerShell):**

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS / Linux:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the Flask app:**

   ```bash
   python app.py
   ```

   Then open [http://localhost:5000](http://localhost:5000) in your browser.

---

## Usage

1. Enter or paste text into the input box (or click **Positive sample** / **Negative sample** to pre-fill an example).
2. Click **Analyze Sentiment** to view the predicted sentiment (`😊 Positive` or `😞 Negative`).
3. Click **Clear** to reset the input and result.

---

## Running Tests

### Python Unit Tests

Run with `unittest`:

```bash
python -m unittest discover -s tests -v
```

Or with `pytest`:

```bash
python -m pytest -v
```

### Playwright E2E Tests (CommonJS)

1. Install Node dependencies and Chromium (first time only):

   ```bash
   npm install
   npx playwright install chromium
   ```

2. Run the E2E suite (automatically starts the Flask server on `http://127.0.0.1:5000`):

   ```bash
   npm run test:e2e
   ```

   Run in headed mode:

   ```bash
   npm run test:e2e:headed
   ```

### Run All Tests

```bash
npm test
```

---

## License

This project is licensed under the [MIT License](LICENSE).
