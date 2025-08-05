"""
AI-powered email reply generator using OpenRouter.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.ai_generator import AIGenerator
from utils.email_summarizer import EmailSummarizer
from utils.sentiment_analyzer import SentimentAnalyzer
from config import Config

class ReplyGenerator:
    def __init__(self):
        self.ai_generator = AIGenerator()
        self.email_summarizer = EmailSummarizer()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.use_ai = Config.USE_AI and (Config.OPENROUTER_API_KEY or Config.OPENAI_API_KEY)
    
    def generate_reply(self, email_text: str, force_template: bool = False) -> tuple[str, str]:
        """
        Generate a reply using AI.
        Returns: (reply_text, mode_used)
        """
        if not email_text.strip():
            return "No email content provided.", "error"
        
        # Try AI if available
        if self.use_ai:
            try:
                ai_reply = self.ai_generator.generate_ai_reply(email_text)
                if ai_reply:
                    return ai_reply, "ai"
                else:
                    return "AI generation failed. Please check your API key and try again.", "error"
            except Exception as e:
                print(f"AI generation failed: {e}")
                return f"AI generation failed: {str(e)}", "error"
        
        return "AI is not available. Please check your configuration.", "error"
    
    def get_available_modes(self) -> list:
        """Get list of available generation modes"""
        modes = []
        if self.use_ai:
            modes.append("ai")
        return modes
    
    def is_ai_available(self) -> bool:
        """Check if AI generation is available"""
        return self.use_ai
    
    def get_ai_status(self) -> str:
        """Get detailed AI status information"""
        if Config.USE_OPENROUTER and Config.OPENROUTER_API_KEY:
            return f"✅ Using OpenRouter with model: {Config.OPENROUTER_MODEL}"
        elif Config.OPENAI_API_KEY:
            return f"✅ Using OpenAI with model: {Config.OPENAI_MODEL}"
        else:
            return "❌ No API key configured"
    
    def generate_summary(self, email_text: str, summary_type: str = "stuff") -> tuple[str, str]:
        """
        Generate a summary of the email.
        Returns: (summary_text, status)
        """
        if not email_text.strip():
            return "No email content provided.", "error"
        
        if self.use_ai and self.email_summarizer.is_available():
            try:
                summary = self.email_summarizer.summarize_email(email_text, summary_type)
                if summary:
                    return summary, "success"
                else:
                    return "Summary generation failed. Please check your API key and try again.", "error"
            except Exception as e:
                print(f"Summary generation failed: {e}")
                return f"Summary generation failed: {str(e)}", "error"
        
        return "AI summarization is not available. Please check your configuration.", "error"
    
    def get_summary_types(self) -> list:
        """Get available summarization chain types"""
        return self.email_summarizer.get_summary_types()
    
    def is_summarization_available(self) -> bool:
        """Check if summarization is available"""
        return self.use_ai and self.email_summarizer.is_available()
    
    def analyze_sentiment(self, email_text: str, analysis_type: str = "combined") -> tuple[dict, str]:
        """
        Analyze sentiment of the email.
        Returns: (analysis_results, status)
        """
        if not email_text.strip():
            return {}, "error"
        
        if self.sentiment_analyzer.is_available():
            try:
                if analysis_type == "combined":
                    results = self.sentiment_analyzer.analyze_sentiment_combined(email_text)
                elif analysis_type == "llm":
                    sentiment, confidence, explanation = self.sentiment_analyzer.analyze_sentiment_llm(email_text)
                    results = {
                        "final_sentiment": sentiment,
                        "confidence_score": confidence,
                        "llm_analysis": {"sentiment": sentiment, "confidence": confidence, "explanation": explanation},
                        "analysis_method": "llm_only"
                    }
                elif analysis_type == "ml":
                    sentiment, confidence = self.sentiment_analyzer.analyze_sentiment_ml(email_text)
                    results = {
                        "final_sentiment": sentiment,
                        "confidence_score": confidence,
                        "ml_analysis": {"sentiment": sentiment, "confidence": confidence, "model_type": self.sentiment_analyzer.model_type},
                        "analysis_method": "ml_only"
                    }
                else:
                    results = self.sentiment_analyzer.analyze_sentiment_combined(email_text)
                
                if results:
                    return results, "success"
                else:
                    return {}, "error"
            except Exception as e:
                print(f"Sentiment analysis failed: {e}")
                return {"error": str(e)}, "error"
        
        return {"error": "Sentiment analysis not available"}, "error"
    
    def get_sentiment_models(self) -> list:
        """Get available sentiment analysis models"""
        return self.sentiment_analyzer.get_available_models()
    
    def is_sentiment_available(self) -> bool:
        """Check if sentiment analysis is available"""
        return self.sentiment_analyzer.is_available() 