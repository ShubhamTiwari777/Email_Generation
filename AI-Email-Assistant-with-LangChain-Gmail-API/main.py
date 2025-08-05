import streamlit as st
import sys
import os
from urllib.parse import quote

# Ensure the utils directory is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.reply_generator import ReplyGenerator
from config import Config

st.set_page_config(page_title="Email Reply Helper", layout="centered")

st.title("📧 Email Reply Helper")
st.write("Paste an email, generate a reply using AI, and open it in Gmail with one click.")

# Initialize the reply generator
@st.cache_resource
def get_reply_generator():
    return ReplyGenerator()

reply_generator = get_reply_generator()

# --- Session State Initialization ---
if 'generated_reply' not in st.session_state:
    st.session_state.generated_reply = ""
if 'generation_mode' not in st.session_state:
    st.session_state.generation_mode = ""
if 'email_summary' not in st.session_state:
    st.session_state.email_summary = ""
if 'summary_type' not in st.session_state:
    st.session_state.summary_type = "stuff"
if 'sentiment_analysis' not in st.session_state:
    st.session_state.sentiment_analysis = {}
if 'sentiment_model' not in st.session_state:
    st.session_state.sentiment_model = "combined"

# --- Sidebar Configuration ---
st.sidebar.header("⚙️ Configuration")

# Show AI status
ai_status = reply_generator.get_ai_status()
if "✅" in ai_status:
    st.sidebar.success(ai_status)
else:
    st.sidebar.error(ai_status)
    st.sidebar.warning("AI is not available. Please check your configuration.")

# Model selection for OpenRouter
if Config.USE_OPENROUTER and Config.OPENROUTER_API_KEY:
    st.sidebar.subheader("🤖 AI Model Selection")
    available_models = Config.get_available_models()
    selected_model = st.sidebar.selectbox(
        "Choose Model:",
        available_models,
        index=available_models.index(Config.OPENROUTER_MODEL) if Config.OPENROUTER_MODEL in available_models else 0
    )
    
    # Update model if changed
    if selected_model != Config.OPENROUTER_MODEL:
        st.sidebar.info(f"Model changed to: {selected_model}")
        # Note: In a real app, you'd want to update the config dynamically

# Summarization options
if reply_generator.is_summarization_available():
    st.sidebar.subheader("📋 Email Summarization")
    summary_types = reply_generator.get_summary_types()
    selected_summary_type = st.sidebar.selectbox(
        "Summarization Chain:",
        summary_types,
        index=summary_types.index(st.session_state.summary_type) if st.session_state.summary_type in summary_types else 0,
        help="• stuff: Fast, simple summary\n• map_reduce: Better for long emails\n• refine: Most detailed analysis"
    )
    st.session_state.summary_type = selected_summary_type

# Sentiment Analysis options
if reply_generator.is_sentiment_available():
    st.sidebar.subheader("🎭 Sentiment Analysis")
    sentiment_models = reply_generator.get_sentiment_models()
    if 'sentiment_model' not in st.session_state:
        st.session_state.sentiment_model = "combined" if "combined" in sentiment_models else sentiment_models[0]
    
    selected_sentiment_model = st.sidebar.selectbox(
        "Analysis Method:",
        sentiment_models,
        index=sentiment_models.index(st.session_state.sentiment_model) if st.session_state.sentiment_model in sentiment_models else 0,
        help="• combined: LLM + ML consensus\n• llm: AI interpretation\n• ml: TF-IDF + ML model"
    )
    st.session_state.sentiment_model = selected_sentiment_model

# --- UI Components ---

# 1. Input for the original email
st.header("1. Paste the Email You Received")
email_content = st.text_area(
    "Incoming Email Content:",
    height=150,
    placeholder="Hi, I was wondering if we could schedule a meeting for next week..."
)

# 2. Email Summary Section
st.header("2. Email Summary")
col1, col2 = st.columns([3, 1])
with col1:
    st.write("Get a quick summary of the email content using AI summarization chains.")
with col2:
    if st.button("📋 Generate Summary", type="secondary"):
        if email_content.strip():
            with st.spinner(f"Generating summary using {st.session_state.summary_type} chain..."):
                summary, status = reply_generator.generate_summary(email_content, st.session_state.summary_type)
                st.session_state.email_summary = summary
                st.session_state.summary_status = status
        else:
            st.warning("Please paste the email content above.")

# Display summary if generated
if st.session_state.email_summary:
    if hasattr(st.session_state, 'summary_status') and st.session_state.summary_status == "success":
        st.success(f"✅ Summary generated using {st.session_state.summary_type} chain")
        with st.expander("📋 Email Summary", expanded=True):
            st.write(st.session_state.email_summary)
    else:
        st.error("❌ Error generating summary")
        st.write(st.session_state.email_summary)

# 3. Sentiment Analysis Section
st.header("3. Email Sentiment Analysis")
col1, col2 = st.columns([3, 1])
with col1:
    st.write("Analyze the emotional tone and sentiment of the email using AI and machine learning.")
with col2:
    if st.button("🎭 Analyze Sentiment", type="secondary"):
        if email_content.strip():
            with st.spinner(f"Analyzing sentiment using {st.session_state.sentiment_model} method..."):
                analysis, status = reply_generator.analyze_sentiment(email_content, st.session_state.sentiment_model)
                st.session_state.sentiment_analysis = analysis
                st.session_state.sentiment_status = status
        else:
            st.warning("Please paste the email content above.")

# Display sentiment analysis if generated
if st.session_state.sentiment_analysis:
    if hasattr(st.session_state, 'sentiment_status') and st.session_state.sentiment_status == "success":
        analysis = st.session_state.sentiment_analysis
        final_sentiment = analysis.get('final_sentiment', 'neutral')
        confidence = analysis.get('confidence_score', 0.0)
        
        # Get emoji for sentiment
        from utils.sentiment_analyzer import SentimentAnalyzer
        temp_analyzer = SentimentAnalyzer()
        emoji = temp_analyzer.get_sentiment_emoji(final_sentiment)
        
        st.success(f"✅ Sentiment analysis completed using {analysis.get('analysis_method', 'unknown')} method")
        
        with st.expander(f"🎭 Sentiment Analysis Results {emoji}", expanded=True):
            # Main result
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Overall Sentiment", final_sentiment.title(), delta=None)
            with col2:
                st.metric("Confidence Score", f"{confidence:.2f}", delta=None)
            with col3:
                st.metric("Method Used", analysis.get('analysis_method', 'N/A').replace('_', ' ').title(), delta=None)
            
            # Detailed results
            if 'llm_analysis' in analysis and analysis['llm_analysis']:
                st.subheader("🤖 LLM Analysis")
                llm_data = analysis['llm_analysis']
                st.write(f"**Sentiment:** {llm_data.get('sentiment', 'N/A').title()}")
                st.write(f"**Confidence:** {llm_data.get('confidence', 0):.2f}")
                if 'explanation' in llm_data:
                    st.write(f"**Explanation:** {llm_data['explanation']}")
            
            if 'ml_analysis' in analysis and analysis['ml_analysis']:
                st.subheader("🔬 Machine Learning Analysis")
                ml_data = analysis['ml_analysis']
                st.write(f"**Sentiment:** {ml_data.get('sentiment', 'N/A').title()}")
                st.write(f"**Confidence:** {ml_data.get('confidence', 0):.2f}")
                st.write(f"**Model Type:** {ml_data.get('model_type', 'N/A').replace('_', ' ').title()}")
            
            # Additional insights
            if 'email_length' in analysis:
                st.info(f"📊 Email contains {analysis['email_length']} words")
    else:
        st.error("❌ Error analyzing sentiment")
        if st.session_state.sentiment_analysis.get('error'):
            st.write(st.session_state.sentiment_analysis['error'])

# 4. Inputs for reply details
st.header("4. Prepare Your Reply")
col1, col2 = st.columns(2)
with col1:
    recipient = st.text_input("Recipient's Email:", placeholder="original_sender@example.com")
with col2:
    subject = st.text_input("Subject:", value="Re: Your Email")

# 5. Generate the reply
if st.button("🤖 Generate AI Reply", type="primary"):
    if email_content.strip():
        with st.spinner("Generating AI reply..."):
            reply, mode = reply_generator.generate_reply(email_content, force_template=False)
            st.session_state.generated_reply = reply
            st.session_state.generation_mode = mode
    else:
        st.warning("Please paste the email content above.")

# 6. Display the generated reply and provide the send link
if st.session_state.generated_reply:
    st.header("5. Your Generated Reply")
    
    # Show which mode was used
    if st.session_state.generation_mode == "ai":
        st.success("✅ Reply generated using AI (LangChain)")
    else:
        st.error("❌ Error generating reply")
    
    edited_reply = st.text_area(
        "You can edit the reply here:",
        value=st.session_state.generated_reply,
        height=200
    )

    if recipient:
        # URL-encode the body and subject for the mailto link
        encoded_subject = quote(subject)
        encoded_body = quote(edited_reply)
        
        # Create the mailto link
        mailto_link = f"mailto:{recipient}?subject={encoded_subject}&body={encoded_body}"
        
        # Display the button as a link
        st.markdown(
            f'<a href="{mailto_link}" target="_blank" style="display: inline-block; padding: 12px 20px; background-color: #4CAF50; color: white; text-align: center; text-decoration: none; font-size: 16px; border-radius: 8px;">🚀 Send via Gmail</a>',
            unsafe_allow_html=True
        )
    else:
        st.warning("Please enter the recipient's email to create the 'Send' link.")
