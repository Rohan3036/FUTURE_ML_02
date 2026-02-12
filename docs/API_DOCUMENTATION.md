# 📚 API Documentation - Support Ticket Classification System

## Overview

The Support Ticket Classification API provides RESTful endpoints for classifying customer support tickets using machine learning. The API predicts both the ticket type and priority level with confidence scores.

**Base URL:** `http://localhost:5000`

**Version:** 1.0.0

---

## Authentication

Currently, the API does not require authentication. For production deployment, implement API key authentication or OAuth 2.0.

---

## Endpoints

### 1. Home / API Information

Get general information about the API.

**Endpoint:** `GET /`

**Response:**
```json
{
  "name": "Support Ticket Classification API",
  "version": "1.0.0",
  "status": "running",
  "endpoints": {
    "GET /": "API information",
    "GET /health": "Health check",
    "GET /model/info": "Model metadata",
    "POST /predict": "Classify single ticket",
    "POST /predict_batch": "Classify multiple tickets"
  }
}
```

---

### 2. Health Check

Check if the API is running and models are loaded.

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-02-09T21:30:00",
  "models_loaded": true
}
```

---

### 3. Model Information

Get metadata about the loaded models.

**Endpoint:** `GET /model/info`

**Response:**
```json
{
  "loaded_at": "2024-02-09T21:00:00",
  "ticket_type_model": "LogisticRegression",
  "priority_model": "GradientBoostingClassifier",
  "status": "ready"
}
```

---

### 4. Single Ticket Prediction

Classify a single support ticket.

**Endpoint:** `POST /predict`

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**
```json
{
  "text": "I'm having trouble logging into my account. The password reset link doesn't work."
}
```

**Response (200 OK):**
```json
{
  "ticket_type": "Technical issue",
  "priority": "High",
  "ticket_type_confidence": 0.8542,
  "priority_confidence": 0.7234,
  "processed_text": "trouble logging account password reset link work...",
  "timestamp": "2024-02-09T21:30:00"
}
```

**Error Response (400 Bad Request):**
```json
{
  "error": "Missing 'text' field in request"
}
```

**Error Response (500 Internal Server Error):**
```json
{
  "error": "Error message details"
}
```

---

### 5. Batch Ticket Prediction

Classify multiple support tickets in a single request.

**Endpoint:** `POST /predict_batch`

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**
```json
{
  "tickets": [
    {
      "id": "TICKET-001",
      "text": "I need a refund for my recent purchase."
    },
    {
      "id": "TICKET-002",
      "text": "How do I cancel my subscription?"
    },
    {
      "id": "TICKET-003",
      "text": "The product is not working as expected."
    }
  ]
}
```

**Response (200 OK):**
```json
{
  "predictions": [
    {
      "id": "TICKET-001",
      "ticket_type": "Refund request",
      "priority": "Medium",
      "ticket_type_confidence": 0.9123,
      "priority_confidence": 0.7845
    },
    {
      "id": "TICKET-002",
      "ticket_type": "Cancellation request",
      "priority": "Low",
      "ticket_type_confidence": 0.8756,
      "priority_confidence": 0.8234
    },
    {
      "id": "TICKET-003",
      "ticket_type": "Technical issue",
      "priority": "High",
      "ticket_type_confidence": 0.8234,
      "priority_confidence": 0.7123
    }
  ],
  "total_processed": 3,
  "timestamp": "2024-02-09T21:30:00"
}
```

---

## Ticket Types

The API classifies tickets into the following categories:

1. **Technical issue** - Problems with products or services
2. **Billing inquiry** - Questions about charges or payments
3. **Refund request** - Requests for money back
4. **Product inquiry** - Questions about products
5. **Cancellation request** - Requests to cancel services

---

## Priority Levels

The API assigns one of four priority levels:

1. **Critical** - Urgent issues requiring immediate attention
2. **High** - Important issues that should be addressed soon
3. **Medium** - Standard issues with normal priority
4. **Low** - Minor issues or general inquiries

---

## Code Examples

### Python

```python
import requests
import json

# API endpoint
url = "http://localhost:5000/predict"

# Request data
data = {
    "text": "I'm having trouble logging into my account."
}

# Make request
response = requests.post(url, json=data)

# Parse response
if response.status_code == 200:
    result = response.json()
    print(f"Ticket Type: {result['ticket_type']}")
    print(f"Priority: {result['priority']}")
    print(f"Confidence: {result['ticket_type_confidence']:.2%}")
else:
    print(f"Error: {response.json()['error']}")
```

### JavaScript (Node.js)

```javascript
const axios = require('axios');

const url = 'http://localhost:5000/predict';

const data = {
  text: "I'm having trouble logging into my account."
};

axios.post(url, data)
  .then(response => {
    console.log('Ticket Type:', response.data.ticket_type);
    console.log('Priority:', response.data.priority);
    console.log('Confidence:', response.data.ticket_type_confidence);
  })
  .catch(error => {
    console.error('Error:', error.response.data.error);
  });
```

### cURL

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I need help with my billing."}'
```

---

## Rate Limiting

Currently, there are no rate limits. For production deployment, implement rate limiting to prevent abuse.

**Recommended limits:**
- 100 requests per minute per IP
- 1000 requests per hour per IP

---

## Error Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request - Invalid input |
| 500 | Internal Server Error - Server-side issue |

---

## Best Practices

1. **Batch Requests**: Use `/predict_batch` for multiple tickets to reduce API calls
2. **Error Handling**: Always check response status codes
3. **Timeout**: Set reasonable timeout values (e.g., 30 seconds)
4. **Retry Logic**: Implement exponential backoff for failed requests
5. **Logging**: Log all API requests and responses for debugging

---

## Performance

- **Average Response Time**: < 100ms per ticket
- **Throughput**: 100+ tickets per second
- **Availability**: 99.9% uptime (production)

---

## Support

For issues or questions:
- GitHub Issues: [Your GitHub Repo]
- Email: your.email@example.com

---

## Changelog

### Version 1.0.0 (2024-02-09)
- Initial release
- Single and batch prediction endpoints
- Health check and model info endpoints
