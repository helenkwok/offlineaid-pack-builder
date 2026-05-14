# ACCC Scamwatch Demo Inputs

This directory contains the real source documents used for the OfflineAid Scam Resilience (Australia) demo.

## Source Documents

1.  **The Little Book of Scams (2024 English)**
    *   **File:** `little-book-scams-2024-english.pdf`
    *   **Source:** [ACCC Scamwatch](https://www.scamwatch.gov.au/)
    *   **Description:** A comprehensive guide to common scams and how to protect yourself.

2.  **Targeting Scams Report (2025)**
    *   **File:** `targeting-scams-report-2025.pdf`
    *   **Source:** [ACCC Scamwatch](https://www.scamwatch.gov.au/)
    *   **Description:** Recent data and analysis on scam trends in Australia.

## Usage

These PDFs are the primary inputs for the `make pack` judge-facing demo command. The pipeline extracts text using OCR (Stage 1) and then uses an AI agent to compile the knowledge pack (Stage 2).

```bash
make pack INPUTS=./examples/accc-scams
```

## Licensing

These documents are used as reference materials for the Gemma 4 Good hackathon demo. Please refer to the ACCC website for official licensing and usage terms of their publications.
