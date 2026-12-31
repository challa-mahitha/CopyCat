# CopyCat — Forensic AI & Plagiarism Auditor

**Live Demo:** [challa-mahitha.github.io/CopyCat](https://challa-mahitha.github.io/CopyCat/)

CopyCat is a zero-server, client-side web application for forensic-grade plagiarism detection and AI-generated text analysis. It runs entirely in the browser—your documents never leave your device.

## Features

- **100% Client-Side & Offline-Ready:** Built as a self-contained HTML/JS app with local PDF (`pdf.js`) and Word (`mammoth.js`) parsing via drag-and-drop.
- **Dual Forensic Audit:** Combines **4-gram / TF-IDF source similarity** checks with **psycholinguistic & stylometric AI detection**.
- **Clause-Level Evidence Inspector:** Click any highlighted sentence to inspect its AI probability, SAGE n-gram salience markers, and match evidence.
- **Conversational AI Signature Detection:** Flags modern LLM rhetorical cues beyond formal academic phrasing—including contrastive antithesis, em-dash cadence, and meta sign-offs.
- **Academic False-Positive Dampening:** Accounts for standard IMRAD academic formulae and suppresses uninformative low-band noise.
- **Exportable Reports:** Download audit results as Markdown (`.md`) or print/save directly to PDF.

## Methodology

CopyCat synthesizes peer-reviewed stylometric and forensic research:

- **Rodrigues et al. (*iScience*, 2026):** LIWC psycholinguistic profiling (informality deficit, affective bias, cognitive certainty, motivational drives, perceptual grounding), SAGE log-odds n-gram salience, and sentence-length burstiness.
- **Erol et al. (*Acta Neurochirurgica*, 2025):** ROC-optimal cut-off calibration and 1%–19% low-score noise suppression.
- **Angelier (SSRN, 2026):** False-positive dampening for conventional academic phrasing and collaborative/L2 writing.
- **Ardito (*New Directions for Teaching and Learning*, 2025):** Robustness to style-shifting and conversational LLM paraphrasing.

## Usage

### Online
Open [https://challa-mahitha.github.io/CopyCat/](https://challa-mahitha.github.io/CopyCat/), drag and drop a `.pdf` or `.docx` file, and run the audit.

### Offline / Local
1. Download or clone this repository:
   ```bash
   git clone [https://github.com/challa-mahitha/CopyCat.git](https://github.com/challa-mahitha/CopyCat.git)
