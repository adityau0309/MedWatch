# MedWatch — Early Patient Deterioration Detection System

An AI-powered real-time ICU patient monitoring system that detects early signs of patient deterioration and alerts nursing staff instantly.

## Live Demo
🌐 [medwatch1.netlify.app](https://medwatch1.netlify.app)

## System Architecture
Google Sheets → Dashboard → ML Engine (NEWS2 + Random Forest) → Flowise AI Agent → Groq LLM → Clinical Response → Browser Alert

## Features
- Real-time patient vitals monitoring via Google Sheets
- NEWS2 scoring computed automatically from vitals
- Random Forest ML model with 95% accuracy predicts HIGH or LOW risk
- Trend detection across multiple readings — ↑ Deteriorating / → Stable / ↓ Improving
- Sparkline history chart per patient showing score over time
- Groq AI Agent (Llama 3.3 70B) generates plain-English clinical assessments with action steps
- Multi-channel alerts — browser notification, audio beep, and visual banner when HIGH risk detected
- Fully cloud hosted on Netlify — accessible from any device without installation

## Technology Stack
| Layer | Technology |
|-------|------------|
| Data | Google Sheets |
| ML Training | Python, scikit-learn, Random Forest |
| Clinical Scoring | NEWS2 — National Early Warning Score 2 |
| AI Agent | Flowise + Groq Llama 3.3 70B |
| Frontend | HTML, CSS, JavaScript |
| Hosting | Netlify |

## Files
- `train_model.py` — trains the Random Forest model and saves medwatch_model.pkl
- `medwatch_model.pkl` — the trained ML model
- `index.html` — the live dashboard

## How to Run
1. Run `train_model.py` in Google Colab to train the model
2. Set up Flowise with Custom JS Function + Prompt Template + Groq nodes
3. Open `index.html`, connect to your Flowise endpoint and add your API key
4. Add patient data to Google Sheets
5. Open the live link and click Analyze on any patient card

## Project
Semester 8 Capstone Project | Gujarat Technological University | 2025-26
Microsoft Elevate Internship — FICE Company Pvt. Ltd.

## Developer
Aaditya Upadhyaya — Information Technology, GTU
