
"""
Email sentiment analysis using both LangChain LLM and scikit-learn models.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import pickle
from typing import Dict, Tuple, List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from config import Config

class SentimentAnalyzer:
    def __init__(self):
        self.llm = None
        self.ml_model = None
        self.vectorizer = None
        self.model_type = "logistic_regression"  # or "naive_bayes"
        self.setup_llm()
        self.setup_ml_model()
    
    def setup_llm(self):
        """Setup the LangChain LLM for sentiment analysis"""
        try:
            if Config.USE_OPENROUTER and Config.OPENROUTER_API_KEY:
                self.llm = ChatOpenAI(
                    model=Config.OPENROUTER_MODEL,
                    temperature=0.1,  # Lower temperature for consistent sentiment analysis
                    api_key=Config.OPENROUTER_API_KEY,
                    base_url=Config.OPENROUTER_BASE_URL,
                    default_headers={
                        "HTTP-Referer": "https://github.com/your-repo/email-reply-helper",
                        "X-Title": "Email Reply Helper"
                    }
                )
                print(f"✅ Sentiment Analyzer using OpenRouter with model: {Config.OPENROUTER_MODEL}")
            elif Config.OPENAI_API_KEY:
                self.llm = ChatOpenAI(
                    model=Config.OPENAI_MODEL,
                    temperature=0.1,
                    api_key=Config.OPENAI_API_KEY
                )
                print(f"✅ Sentiment Analyzer using OpenAI with model: {Config.OPENAI_MODEL}")
            else:
                print("❌ No API key found for sentiment analysis")
                self.llm = None
        except Exception as e:
            print(f"Error setting up sentiment analysis model: {e}")
            self.llm = None
    
    def setup_ml_model(self):
        """Setup scikit-learn model with TF-IDF features"""
        try:
            # Create sample training data for email sentiment analysis
            # In a real-world scenario, you'd use a larger, more diverse dataset
            training_data = [
                # Positive emails
                ("Thank you so much for your help! This is exactly what I needed.", "positive"),
                ("Great work on the project! I'm impressed with the results.", "positive"),
                ("I appreciate your quick response. Looking forward to working together.", "positive"),
                ("Excellent presentation today! The team was very engaged.", "positive"),
                ("Thanks for the update. Everything looks good to proceed.", "positive"),
                ("I'm excited about this opportunity. Let's move forward.", "positive"),
                ("Your solution worked perfectly! Thank you for the assistance.", "positive"),
                ("Great meeting today. I think we're on the right track.", "positive"),
                ("I'm pleased with the progress we've made so far.", "positive"),
                ("Thank you for your patience and understanding.", "positive"),
                
                # Negative emails
                ("I'm disappointed with the delay in the project delivery.", "negative"),
                ("This is unacceptable. We need to fix this immediately.", "negative"),
                ("I'm frustrated with the lack of communication on this issue.", "negative"),
                ("The quality of work is below our expectations.", "negative"),
                ("We're facing serious problems that need urgent attention.", "negative"),
                ("I'm concerned about the budget overrun on this project.", "negative"),
                ("This approach is not working. We need to change direction.", "negative"),
                ("I'm unhappy with the current situation and need resolution.", "negative"),
                ("The deadline has been missed again. This is problematic.", "negative"),
                ("I disagree with this decision and think it's a mistake.", "negative"),
                
                # Neutral emails
                ("Please review the attached document and provide feedback.", "neutral"),
                ("The meeting is scheduled for next Tuesday at 2 PM.", "neutral"),
                ("I'm forwarding this email for your information and action.", "neutral"),
                ("Please find the requested report attached to this email.", "neutral"),
                ("We need to discuss the project timeline in our next meeting.", "neutral"),
                ("I'm writing to inform you about the policy changes.", "neutral"),
                ("The document has been updated with the latest information.", "neutral"),
                ("Please confirm your attendance for the upcoming conference.", "neutral"),
                ("I'm reaching out to schedule a follow-up meeting.", "neutral"),
                ("The system maintenance is scheduled for this weekend.", "neutral")
            ]
            
            # Prepare data
            texts = [item[0] for item in training_data]
            labels = [item[1] for item in training_data]
            
            # Create TF-IDF vectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                lowercase=True
            )
            
            # Vectorize the text data
            X = self.vectorizer.fit_transform(texts)
            
            # Train the model
            if self.model_type == "logistic_regression":
                self.ml_model = LogisticRegression(random_state=42)
            else:
                self.ml_model = MultinomialNB()
            
            self.ml_model.fit(X, labels)
            print(f"✅ ML Sentiment model ({self.model_type}) trained successfully")
            
        except Exception as e:
            print(f"Error setting up ML sentiment model: {e}")
            self.ml_model = None
            self.vectorizer = None
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for analysis"""
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text.strip())
        # Remove email headers and signatures (basic cleanup)
        text = re.sub(r'From:.*?\n', '', text)
        text = re.sub(r'To:.*?\n', '', text)
        text = re.sub(r'Subject:.*?\n', '', text)
        text = re.sub(r'--.*', '', text)  # Remove signature lines
        return text
    
    def analyze_sentiment_llm(self, email_text: str) -> Tuple[str, float, str]:
        """
        Analyze sentiment using LangChain LLM
        Returns: (sentiment, confidence, explanation)
        """
        if not self.llm:
            return "neutral", 0.0, "LLM not available"
        
        try:
            prompt_template = """
            Analyze the sentiment of this email and provide a detailed assessment.
            
            Email content:
            {email_text}
            
            Please analyze the sentiment and respond in this exact format:
            SENTIMENT: [Positive/Negative/Neutral]
            CONFIDENCE: [0.0-1.0]
            EXPLANATION: [Brief explanation of why you classified it this way, mentioning key emotional indicators]
            
            Consider:
            - Overall tone and emotional language
            - Context and intent of the message
            - Urgency level and politeness
            - Professional vs personal communication style
            """
            
            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["email_text"]
            )
            
            # Generate analysis
            response = self.llm.invoke(prompt.format(email_text=self.preprocess_text(email_text)))
            result = response.content.strip()
            
            # Parse the response
            sentiment = "neutral"
            confidence = 0.0
            explanation = "Analysis completed"
            
            for line in result.split('\n'):
                if line.startswith('SENTIMENT:'):
                    sentiment = line.split(':', 1)[1].strip().lower()
                elif line.startswith('CONFIDENCE:'):
                    try:
                        confidence = float(line.split(':', 1)[1].strip())
                    except ValueError:
                        confidence = 0.5
                elif line.startswith('EXPLANATION:'):
                    explanation = line.split(':', 1)[1].strip()
            
            return sentiment, confidence, explanation
            
        except Exception as e:
            print(f"Error in LLM sentiment analysis: {e}")
            return "neutral", 0.0, f"Error: {str(e)}"
    
    def analyze_sentiment_ml(self, email_text: str) -> Tuple[str, float]:
        """
        Analyze sentiment using scikit-learn model with TF-IDF
        Returns: (sentiment, confidence)
        """
        if not self.ml_model or not self.vectorizer:
            return "neutral", 0.0
        
        try:
            # Preprocess and vectorize
            processed_text = self.preprocess_text(email_text)
            X = self.vectorizer.transform([processed_text])
            
            # Predict sentiment
            prediction = self.ml_model.predict(X)[0]
            
            # Get confidence (probability)
            if hasattr(self.ml_model, 'predict_proba'):
                probabilities = self.ml_model.predict_proba(X)[0]
                confidence = max(probabilities)
            else:
                # For models without predict_proba, use decision function
                confidence = 0.7  # Default confidence
            
            return prediction, confidence
            
        except Exception as e:
            print(f"Error in ML sentiment analysis: {e}")
            return "neutral", 0.0
    
    def analyze_sentiment_combined(self, email_text: str) -> Dict:
        """
        Perform comprehensive sentiment analysis using both approaches
        Returns: Dictionary with all analysis results
        """
        results = {
            "email_length": len(email_text.split()),
            "llm_analysis": {},
            "ml_analysis": {},
            "final_sentiment": "neutral",
            "confidence_score": 0.0,
            "analysis_method": "combined"
        }
        
        # LLM Analysis
        if self.llm:
            llm_sentiment, llm_confidence, llm_explanation = self.analyze_sentiment_llm(email_text)
            results["llm_analysis"] = {
                "sentiment": llm_sentiment,
                "confidence": llm_confidence,
                "explanation": llm_explanation
            }
        
        # ML Analysis
        if self.ml_model:
            ml_sentiment, ml_confidence = self.analyze_sentiment_ml(email_text)
            results["ml_analysis"] = {
                "sentiment": ml_sentiment,
                "confidence": ml_confidence,
                "model_type": self.model_type
            }
        
        # Combine results
        if results["llm_analysis"] and results["ml_analysis"]:
            llm_sent = results["llm_analysis"]["sentiment"]
            ml_sent = results["ml_analysis"]["sentiment"]
            llm_conf = results["llm_analysis"]["confidence"]
            ml_conf = results["ml_analysis"]["confidence"]
            
            # If both agree, use higher confidence
            if llm_sent == ml_sent:
                results["final_sentiment"] = llm_sent
                results["confidence_score"] = max(llm_conf, ml_conf)
            else:
                # Use the one with higher confidence
                if llm_conf > ml_conf:
                    results["final_sentiment"] = llm_sent
                    results["confidence_score"] = llm_conf
                    results["analysis_method"] = "llm_primary"
                else:
                    results["final_sentiment"] = ml_sent
                    results["confidence_score"] = ml_conf
                    results["analysis_method"] = "ml_primary"
        
        elif results["llm_analysis"]:
            results["final_sentiment"] = results["llm_analysis"]["sentiment"]
            results["confidence_score"] = results["llm_analysis"]["confidence"]
            results["analysis_method"] = "llm_only"
        
        elif results["ml_analysis"]:
            results["final_sentiment"] = results["ml_analysis"]["sentiment"]
            results["confidence_score"] = results["ml_analysis"]["confidence"]
            results["analysis_method"] = "ml_only"
        
        return results
    
    def get_sentiment_emoji(self, sentiment: str) -> str:
        """Get emoji representation of sentiment"""
        emoji_map = {
            "positive": "😊",
            "negative": "😞", 
            "neutral": "😐"
        }
        return emoji_map.get(sentiment.lower(), "😐")
    
    def is_available(self) -> bool:
        """Check if sentiment analysis is available"""
        return self.llm is not None or (self.ml_model is not None and self.vectorizer is not None)
    
    def get_available_models(self) -> List[str]:
        """Get list of available sentiment analysis models"""
        models = []
        if self.llm:
            models.append("llm")
        if self.ml_model:
            models.append("ml")
        if self.llm and self.ml_model:
            models.append("combined")
        return models

