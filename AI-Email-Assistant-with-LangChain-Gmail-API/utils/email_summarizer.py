
"""
Email summarization using LangChain summarization chains.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import Config

class EmailSummarizer:
    def __init__(self):
        self.llm = None
        self.setup_llm()
    
    def setup_llm(self):
        """Setup the LangChain LLM for summarization"""
        try:
            if Config.USE_OPENROUTER and Config.OPENROUTER_API_KEY:
                # Use OpenRouter
                self.llm = ChatOpenAI(
                    model=Config.OPENROUTER_MODEL,
                    temperature=0.3,  # Lower temperature for more consistent summaries
                    api_key=Config.OPENROUTER_API_KEY,
                    base_url=Config.OPENROUTER_BASE_URL,
                    default_headers={
                        "HTTP-Referer": "https://github.com/your-repo/email-reply-helper",
                        "X-Title": "Email Reply Helper"
                    }
                )
                print(f"✅ Summarizer using OpenRouter with model: {Config.OPENROUTER_MODEL}")
            elif Config.OPENAI_API_KEY:
                # Use direct OpenAI
                self.llm = ChatOpenAI(
                    model=Config.OPENAI_MODEL,
                    temperature=0.3,
                    api_key=Config.OPENAI_API_KEY
                )
                print(f"✅ Summarizer using OpenAI with model: {Config.OPENAI_MODEL}")
            else:
                print("❌ No API key found for summarization")
                self.llm = None
        except Exception as e:
            print(f"Error setting up summarization model: {e}")
            self.llm = None
    
    def summarize_email(self, email_text: str, summary_type: str = "stuff") -> str:
        """
        Summarize email using LangChain summarization chains
        
        Args:
            email_text: The email content to summarize
            summary_type: Type of summarization chain ('stuff', 'map_reduce', 'refine')
        
        Returns:
            Summarized text or None if failed
        """
        if not self.llm:
            return None
        
        try:
            # Create document from email text
            docs = [Document(page_content=email_text)]
            
            # For longer emails, split into chunks for map_reduce
            if summary_type == "map_reduce" and len(email_text) > 2000:
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=100
                )
                docs = text_splitter.create_documents([email_text])
            
            # Define custom prompts for email summarization
            if summary_type == "stuff":
                prompt_template = """
                Please provide a concise summary of this email. Focus on:
                - Main purpose/request
                - Key information or details
                - Any action items or deadlines
                - Sender's tone/urgency level
                
                Email content:
                {text}
                
                SUMMARY:"""
                
                PROMPT = PromptTemplate(template=prompt_template, input_variables=["text"])
                chain = load_summarize_chain(
                    self.llm, 
                    chain_type="stuff", 
                    prompt=PROMPT
                )
                
            elif summary_type == "map_reduce":
                map_prompt_template = """
                Summarize this portion of an email, focusing on key points:
                {text}
                SUMMARY:"""
                
                combine_prompt_template = """
                Combine these email summaries into a coherent overview:
                {text}
                
                Provide a final summary covering:
                - Main purpose/request
                - Key information
                - Action items
                - Overall tone
                
                FINAL SUMMARY:"""
                
                MAP_PROMPT = PromptTemplate(template=map_prompt_template, input_variables=["text"])
                COMBINE_PROMPT = PromptTemplate(template=combine_prompt_template, input_variables=["text"])
                
                chain = load_summarize_chain(
                    self.llm,
                    chain_type="map_reduce",
                    map_prompt=MAP_PROMPT,
                    combine_prompt=COMBINE_PROMPT
                )
                
            else:  # refine
                prompt_template = """
                Provide a summary of this email:
                {text}
                SUMMARY:"""
                
                refine_template = """
                Your job is to produce a final summary of an email.
                We have provided an existing summary up to a certain point: {existing_answer}
                We have the opportunity to refine the existing summary with some more context below.
                {text}
                
                Given the new context, refine the original summary focusing on:
                - Main purpose/request
                - Key information
                - Action items
                - Tone/urgency
                
                REFINED SUMMARY:"""
                
                PROMPT = PromptTemplate(template=prompt_template, input_variables=["text"])
                REFINE_PROMPT = PromptTemplate(
                    template=refine_template, 
                    input_variables=["existing_answer", "text"]
                )
                
                chain = load_summarize_chain(
                    self.llm,
                    chain_type="refine",
                    question_prompt=PROMPT,
                    refine_prompt=REFINE_PROMPT
                )
            
            # Generate summary
            result = chain.run(docs)
            return result.strip()
            
        except Exception as e:
            print(f"Error generating email summary: {e}")
            return None
    
    def get_summary_types(self) -> list:
        """Get available summarization chain types"""
        return ["stuff", "map_reduce", "refine"]
    
    def is_available(self) -> bool:
        """Check if summarization is available"""
        return self.llm is not None
