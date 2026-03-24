# Real-Time ML Data Drift & Model Monitoring System

An industry-grade MLOps system that serves real-time machine learning predictions while continuously monitoring for statistical data drift using the Kolmogorov-Smirnov (KS) test. It provides automated logging and HTML-based drift reports upon detecting distribution shifts, ensuring production models remain reliable over time.

## Quick Start
```bash
# Using Docker (Recommended)
docker-compose up --build

# Using Local Environment
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
