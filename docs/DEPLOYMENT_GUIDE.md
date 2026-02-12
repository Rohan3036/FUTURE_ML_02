# 🚀 Deployment Guide - Support Ticket Classification System

## Table of Contents
1. [Local Development Setup](#local-development-setup)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Production Considerations](#production-considerations)

---

## Local Development Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (optional)

### Step 1: Clone Repository
```bash
git clone <your-repo-url>
cd project-2
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Step 5: Train Models
```bash
jupyter notebook notebooks/MASTER_PRESENTATION.ipynb
```
Run all cells to train and save models to `models/` directory.

### Step 6: Run API (Optional)
```bash
python app.py
```
API will be available at `http://localhost:5000`

### Step 7: Run Dashboard (Optional)
```bash
streamlit run dashboard.py
```
Dashboard will be available at `http://localhost:8501`

---

## Docker Deployment

### Prerequisites
- Docker installed
- Docker Compose installed

### Option 1: Docker Compose (Recommended)

**Start all services:**
```bash
docker-compose up --build
```

This will start:
- API on `http://localhost:5000`
- Dashboard on `http://localhost:8501`

**Stop services:**
```bash
docker-compose down
```

### Option 2: Individual Docker Containers

**Build image:**
```bash
docker build -t ticket-classifier .
```

**Run API:**
```bash
docker run -p 5000:5000 --target api ticket-classifier
```

**Run Dashboard:**
```bash
docker run -p 8501:8501 --target dashboard ticket-classifier
```

---

## Cloud Deployment

### AWS Deployment

#### Option 1: AWS EC2

**1. Launch EC2 Instance:**
- AMI: Ubuntu 20.04 LTS
- Instance Type: t2.medium (minimum)
- Security Group: Allow ports 22, 5000, 8501

**2. Connect and Setup:**
```bash
ssh -i your-key.pem ubuntu@your-ec2-ip

# Update system
sudo apt update && sudo apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu

# Install Docker Compose
sudo curl -L "https://github.com/docker/compose/releases/download/v2.20.0/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# Clone repository
git clone <your-repo-url>
cd project-2

# Start services
docker-compose up -d
```

**3. Configure Domain (Optional):**
- Point domain to EC2 IP
- Setup Nginx reverse proxy
- Configure SSL with Let's Encrypt

#### Option 2: AWS Lambda + API Gateway

**1. Create Lambda Function:**
```python
# lambda_function.py
import json
import joblib
from src.data_preprocessing import preprocess_pipeline

# Load models (stored in Lambda layer)
ticket_type_model = joblib.load('/opt/models/ticket_type_classifier.pkl')
vectorizer = joblib.load('/opt/models/tfidf_vectorizer.pkl')

def lambda_handler(event, context):
    body = json.loads(event['body'])
    text = body['text']
    
    # Preprocess and predict
    processed = preprocess_pipeline(text)
    features = vectorizer.transform([processed])
    prediction = ticket_type_model.predict(features)[0]
    
    return {
        'statusCode': 200,
        'body': json.dumps({
            'ticket_type': prediction
        })
    }
```

**2. Create Lambda Layer with Dependencies:**
```bash
mkdir python
pip install -r requirements.txt -t python/
zip -r layer.zip python
```

**3. Deploy:**
- Upload layer to Lambda
- Create API Gateway endpoint
- Configure triggers

#### Option 3: AWS SageMaker

```python
# deploy_sagemaker.py
import sagemaker
from sagemaker.sklearn import SKLearnModel

# Create model
sklearn_model = SKLearnModel(
    model_data='s3://your-bucket/model.tar.gz',
    role='your-sagemaker-role',
    entry_point='inference.py',
    framework_version='1.0-1'
)

# Deploy
predictor = sklearn_model.deploy(
    instance_type='ml.t2.medium',
    initial_instance_count=1
)
```

---

### Azure Deployment

#### Option 1: Azure Container Instances

```bash
# Login to Azure
az login

# Create resource group
az group create --name ticket-classifier-rg --location eastus

# Create container registry
az acr create --resource-group ticket-classifier-rg --name ticketclassifieracr --sku Basic

# Build and push image
az acr build --registry ticketclassifieracr --image ticket-classifier:v1 .

# Deploy container
az container create \
  --resource-group ticket-classifier-rg \
  --name ticket-classifier-api \
  --image ticketclassifieracr.azurecr.io/ticket-classifier:v1 \
  --dns-name-label ticket-classifier \
  --ports 5000
```

#### Option 2: Azure App Service

```bash
# Create App Service plan
az appservice plan create --name ticket-classifier-plan --resource-group ticket-classifier-rg --sku B1 --is-linux

# Create web app
az webapp create --resource-group ticket-classifier-rg --plan ticket-classifier-plan --name ticket-classifier-app --deployment-container-image-name ticketclassifieracr.azurecr.io/ticket-classifier:v1
```

---

### Google Cloud Platform (GCP)

#### Option 1: Cloud Run

```bash
# Authenticate
gcloud auth login

# Set project
gcloud config set project YOUR_PROJECT_ID

# Build and push to Container Registry
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/ticket-classifier

# Deploy to Cloud Run
gcloud run deploy ticket-classifier \
  --image gcr.io/YOUR_PROJECT_ID/ticket-classifier \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

#### Option 2: Google Kubernetes Engine (GKE)

```bash
# Create cluster
gcloud container clusters create ticket-classifier-cluster --num-nodes=3

# Deploy application
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
```

---

## Production Considerations

### 1. Environment Variables

Create `.env` file:
```env
FLASK_ENV=production
MODEL_PATH=./models
LOG_LEVEL=INFO
API_KEY=your-secret-key
```

### 2. Logging

Configure production logging:
```python
import logging
from loguru import logger

logger.add(
    "logs/app.log",
    rotation="500 MB",
    retention="10 days",
    level="INFO"
)
```

### 3. Monitoring

**Prometheus + Grafana:**
```yaml
# docker-compose.yml
services:
  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
  
  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
```

### 4. Load Balancing

**Nginx configuration:**
```nginx
upstream api_backend {
    server api1:5000;
    server api2:5000;
    server api3:5000;
}

server {
    listen 80;
    location / {
        proxy_pass http://api_backend;
    }
}
```

### 5. Auto-scaling

**AWS Auto Scaling:**
```bash
aws autoscaling create-auto-scaling-group \
  --auto-scaling-group-name ticket-classifier-asg \
  --min-size 2 \
  --max-size 10 \
  --desired-capacity 3
```

### 6. Security

- Use HTTPS/TLS certificates
- Implement API key authentication
- Rate limiting
- Input validation
- Regular security updates

### 7. Backup & Recovery

```bash
# Backup models
aws s3 sync ./models s3://your-bucket/models-backup/

# Scheduled backups with cron
0 2 * * * /usr/local/bin/backup-models.sh
```

---

## Troubleshooting

### Models not loading
```bash
# Check if models exist
ls -la models/

# Retrain if necessary
jupyter nbconvert --execute notebooks/MASTER_PRESENTATION.ipynb
```

### Port already in use
```bash
# Find process using port
lsof -i :5000

# Kill process
kill -9 <PID>
```

### Docker build fails
```bash
# Clear Docker cache
docker system prune -a

# Rebuild
docker-compose build --no-cache
```

---

## Performance Optimization

1. **Model Optimization:**
   - Use model quantization
   - Implement model caching
   - Use batch predictions

2. **API Optimization:**
   - Enable gzip compression
   - Implement caching (Redis)
   - Use async processing

3. **Infrastructure:**
   - Use CDN for static assets
   - Implement database connection pooling
   - Use load balancers

---

## Support

For deployment issues:
- Check logs: `docker-compose logs`
- GitHub Issues: [Your Repo]
- Email: your.email@example.com
