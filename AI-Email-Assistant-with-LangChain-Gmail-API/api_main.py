
import sys
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional
import uvicorn

# Ensure the utils directory is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.reply_generator import ReplyGenerator
from config import Config

app = FastAPI(
    title="Email Assistant API",
    description="AI-powered email reply generation, summarization, and sentiment analysis API",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the reply generator
reply_generator = ReplyGenerator()

# Pydantic models for request/response
class EmailRequest(BaseModel):
    email_content: str

class ReplyRequest(BaseModel):
    email_content: str
    force_template: bool = False

class SummaryRequest(BaseModel):
    email_content: str
    summary_type: str = "stuff"

class SentimentRequest(BaseModel):
    email_content: str
    analysis_type: str = "combined"

class ReplyResponse(BaseModel):
    reply: str
    mode_used: str
    success: bool
    error: Optional[str] = None

class SummaryResponse(BaseModel):
    summary: str
    summary_type: str
    success: bool
    error: Optional[str] = None

class SentimentResponse(BaseModel):
    analysis: Dict[str, Any]
    success: bool
    error: Optional[str] = None

class StatusResponse(BaseModel):
    ai_status: str
    is_ai_available: bool
    is_summarization_available: bool
    is_sentiment_available: bool
    available_models: list
    summary_types: list
    sentiment_models: list

# API Routes

@app.get("/", response_model=Dict[str, str])
async def root():
    """Welcome endpoint"""
    return {
        "message": "Email Assistant API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get API status and available features"""
    return StatusResponse(
        ai_status=reply_generator.get_ai_status(),
        is_ai_available=reply_generator.is_ai_available(),
        is_summarization_available=reply_generator.is_summarization_available(),
        is_sentiment_available=reply_generator.is_sentiment_available(),
        available_models=Config.get_available_models(),
        summary_types=reply_generator.get_summary_types(),
        sentiment_models=reply_generator.get_sentiment_models()
    )

@app.post("/generate-reply", response_model=ReplyResponse)
async def generate_reply(request: ReplyRequest):
    """Generate an AI reply for the given email"""
    try:
        if not request.email_content.strip():
            raise HTTPException(status_code=400, detail="Email content cannot be empty")
        
        reply, mode = reply_generator.generate_reply(
            request.email_content, 
            force_template=request.force_template
        )
        
        success = mode != "error"
        error = None if success else reply
        
        return ReplyResponse(
            reply=reply if success else "",
            mode_used=mode,
            success=success,
            error=error
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/summarize", response_model=SummaryResponse)
async def summarize_email(request: SummaryRequest):
    """Generate a summary of the email"""
    try:
        if not request.email_content.strip():
            raise HTTPException(status_code=400, detail="Email content cannot be empty")
        
        if request.summary_type not in reply_generator.get_summary_types():
            raise HTTPException(status_code=400, detail="Invalid summary type")
        
        summary, status = reply_generator.generate_summary(
            request.email_content, 
            request.summary_type
        )
        
        success = status == "success"
        error = None if success else summary
        
        return SummaryResponse(
            summary=summary if success else "",
            summary_type=request.summary_type,
            success=success,
            error=error
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-sentiment", response_model=SentimentResponse)
async def analyze_sentiment(request: SentimentRequest):
    """Analyze sentiment of the email"""
    try:
        if not request.email_content.strip():
            raise HTTPException(status_code=400, detail="Email content cannot be empty")
        
        available_models = reply_generator.get_sentiment_models()
        if request.analysis_type not in available_models:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid analysis type. Available: {available_models}"
            )
        
        analysis, status = reply_generator.analyze_sentiment(
            request.email_content, 
            request.analysis_type
        )
        
        success = status == "success"
        error = None if success else analysis.get("error", "Unknown error")
        
        return SentimentResponse(
            analysis=analysis if success else {},
            success=success,
            error=error
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "email-assistant-api"}

# Additional utility endpoints

@app.get("/models")
async def get_available_models():
    """Get list of available AI models"""
    return {"models": Config.get_available_models()}

@app.get("/summary-types")
async def get_summary_types():
    """Get list of available summary types"""
    return {"summary_types": reply_generator.get_summary_types()}

@app.get("/sentiment-models")
async def get_sentiment_models():
    """Get list of available sentiment analysis models"""
    return {"sentiment_models": reply_generator.get_sentiment_models()}

if __name__ == "__main__":
    # Get port from environment or default to 5000
    port = int(os.getenv("PORT", 5000))
    
    print(f"🚀 Starting Email Assistant API on port {port}")
    print(f"📚 API Documentation: http://0.0.0.0:{port}/docs")
    print(f"🔧 Health Check: http://0.0.0.0:{port}/health")
    
    uvicorn.run(
        "api_main:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )
