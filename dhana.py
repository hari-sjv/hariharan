import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from huggingface_hub import InferenceClient
from ibm_watson import AssistantV2
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
import os
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# Set page configuration
st.set_page_config(
    page_title="Personal Finance Chatbot",
    page_icon="💰",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        max-height: 400px;
        overflow-y: auto;
    }
    .user-message {
        background-color: #2E86AB;
        color: white;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
        text-align: right;
    }
    .bot-message {
        background-color: #A23B72;
        color: white;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
    }
    .api-status {
        padding: 5px 10px;
        border-radius: 15px;
        font-size: 0.8rem;
        margin: 2px;
    }
    .status-connected { background-color: #4CAF50; color: white; }
    .status-disconnected { background-color: #f44336; color: white; }
</style>
""", unsafe_allow_html=True)

# Initialize AI clients
def initialize_ai_clients():
    """Initialize all AI service clients"""
    clients = {
        'watson_connected': False,
        'huggingface_connected': False,
        'watson_assistant': None,
        'huggingface_client': None,
        'assistant_id': None
    }
    
    # IBM Watson Setup
    try:
        watson_api_key = os.getenv('IBM_WATSON_API_KEY')
        watson_url = os.getenv('IBM_WATSON_URL')
        watson_assistant_id = os.getenv('IBM_WATSON_ASSISTANT_ID')
        
        if watson_api_key and watson_url:
            authenticator = IAMAuthenticator(watson_api_key)
            assistant = AssistantV2(
                version='2023-06-15',
                authenticator=authenticator
            )
            assistant.set_service_url(watson_url)
            clients['watson_assistant'] = assistant
            clients['assistant_id'] = watson_assistant_id
            clients['watson_connected'] = True
    except Exception as e:
        st.sidebar.error(f"Watson setup error: {str(e)}")
    
    # HuggingFace Setup
    try:
        hf_token = os.getenv('HUGGINGFACE_TOKEN')
        if hf_token:
            clients['huggingface_client'] = InferenceClient(token=hf_token)
            clients['huggingface_connected'] = True
    except Exception as e:
        st.sidebar.error(f"HuggingFace setup error: {str(e)}")
    
    return clients

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'user_data' not in st.session_state:
    st.session_state.user_data = {
        'income': 5000,
        'expenses': 3000,
        'savings_goal': 10000,
        'risk_tolerance': 'Moderate',
        'age': 30,
        'investment_experience': 'Beginner'
    }
if 'ai_clients' not in st.session_state:
    st.session_state.ai_clients = initialize_ai_clients()

# Header
st.markdown('<h1 class="main-header">💰 Personal Finance Chatbot</h1>', unsafe_allow_html=True)
st.markdown("### Intelligent Guidance for Savings, Taxes, and Investments")

# Sidebar for user input and API status
with st.sidebar:
    st.header("📊 Your Financial Profile")
    
    income = st.number_input("Monthly Income ($)", min_value=0, value=st.session_state.user_data['income'])
    expenses = st.number_input("Monthly Expenses ($)", min_value=0, value=st.session_state.user_data['expenses'])
    savings_goal = st.number_input("Savings Goal ($)", min_value=0, value=st.session_state.user_data['savings_goal'])
    risk_tolerance = st.selectbox(
        "Risk Tolerance",
        ["Conservative", "Moderate", "Aggressive"],
        index=["Conservative", "Moderate", "Aggressive"].index(st.session_state.user_data['risk_tolerance'])
    )
    age = st.number_input("Age", min_value=18, max_value=100, value=st.session_state.user_data['age'])
    investment_exp = st.selectbox(
        "Investment Experience",
        ["Beginner", "Intermediate", "Advanced"],
        index=["Beginner", "Intermediate", "Advanced"].index(st.session_state.user_data['investment_experience'])
    )
    
    if st.button("Update Profile"):
        st.session_state.user_data = {
            'income': income,
            'expenses': expenses,
            'savings_goal': savings_goal,
            'risk_tolerance': risk_tolerance,
            'age': age,
            'investment_experience': investment_exp
        }
        st.success("Profile updated successfully!")
    
    # API Status
    st.header("🔌 API Status")
    watson_status = "Connected" if st.session_state.ai_clients['watson_connected'] else "Disconnected"
    hf_status = "Connected" if st.session_state.ai_clients['huggingface_connected'] else "Disconnected"
    
    st.markdown(f'<span class="api-status status-{"connected" if st.session_state.ai_clients["watson_connected"] else "disconnected"}">IBM Watson: {watson_status}</span>', unsafe_allow_html=True)
    st.markdown(f'<span class="api-status status-{"connected" if st.session_state.ai_clients["huggingface_connected"] else "disconnected"}">HuggingFace: {hf_status}</span>', unsafe_allow_html=True)
    
    # API Configuration Help
    with st.expander("API Setup Help"):
        st.write("""
        1. **IBM Watson**: Get API key from IBM Cloud
        2. **HuggingFace**: Get token from huggingface.co
        3. Create `.env` file with:
        ```
        IBM_WATSON_API_KEY=your_key
        IBM_WATSON_URL=your_url
        IBM_WATSON_ASSISTANT_ID=your_assistant_id
        HUGGINGFACE_TOKEN=your_token
        ```
        """)

# AI Response Functions
def get_watson_response(user_input, user_data):
    """Get response from IBM Watson Assistant"""
    try:
        if st.session_state.ai_clients['watson_connected']:
            # Create context with user data
            context = {
                'skills': {
                    'main skill': {
                        'user_defined': {
                            'user_data': user_data
                        }
                    }
                }
            }
            
            response = st.session_state.ai_clients['watson_assistant'].message(
                assistant_id=st.session_state.ai_clients['assistant_id'],
                input={
                    'message_type': 'text',
                    'text': user_input,
                    'options': {
                        'return_context': True
                    }
                },
                context=context
            ).get_result()
            
            return response['output']['generic'][0]['text']
    except Exception as e:
        st.error(f"Watson error: {str(e)}")
    return None

def get_huggingface_response(user_input, user_data):
    """Get response from HuggingFace models"""
    try:
        if st.session_state.ai_clients['huggingface_connected']:
            # Create enhanced prompt with user context
            enhanced_prompt = f"""
            User financial profile:
            - Age: {user_data['age']}
            - Income: ${user_data['income']}/month
            - Expenses: ${user_data['expenses']}/month
            - Risk tolerance: {user_data['risk_tolerance']}
            - Experience: {user_data['investment_experience']}
            
            User question: {user_input}
            
            As a financial expert, provide helpful, ethical advice:
            """
            
            response = st.session_state.ai_clients['huggingface_client'].text_generation(
                enhanced_prompt,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True
            )
            
            return response
    except Exception as e:
        st.error(f"HuggingFace error: {str(e)}")
    return None

def get_fallback_response(user_input, user_data):
    """Fallback response if AI services are unavailable"""
    input_lower = user_input.lower()
    
    financial_responses = {
        'save': f"Based on your profile, you're saving ${user_data['income'] - user_data['expenses']:,.2f} monthly. To reach your ${user_data['savings_goal']:,.2f} goal, consider: 1) Reduce discretionary spending 2) Increase income streams 3) Automate savings transfers.",
        'invest': {
            'Conservative': 'Conservative portfolio: 60% bonds, 30% index funds, 10% high-yield savings. Expected return: 4-6% annually.',
            'Moderate': 'Balanced portfolio: 50% stocks, 40% bonds, 10% real estate ETFs. Expected return: 6-8% annually.',
            'Aggressive': 'Growth portfolio: 70% stocks, 20% ETFs, 10% alternative investments. Expected return: 8-12% annually.'
        },
        'tax': "Tax strategies: 1) Max out retirement accounts 2) Harvest tax losses 3) Consider Roth IRA conversions 4) Track deductible expenses. Consult a tax professional for personalized advice.",
        'budget': "Recommended budget: 50% needs ($" + str(user_data['income']*0.5) + "), 30% wants ($" + str(user_data['income']*0.3) + "), 20% savings ($" + str(user_data['income']*0.2) + "). Use apps like Mint or YNAB for tracking.",
        'default': "I can help with: investment advice, savings strategies, tax optimization, budgeting, retirement planning. What would you like to discuss?"
    }
    
    if any(word in input_lower for word in ['save', 'saving', 'savings']):
        return financial_responses['save']
    elif any(word in input_lower for word in ['invest', 'investment', 'stock', 'portfolio']):
        return financial_responses['invest'][user_data['risk_tolerance']]
    elif any(word in input_lower for word in ['tax', 'taxes', 'taxation']):
        return financial_responses['tax']
    elif any(word in input_lower for word in ['budget', 'budgeting']):
        return financial_responses['budget']
    else:
        return financial_responses['default']

# Financial overview
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Monthly Savings", f"${income - expenses:,.2f}")
with col2:
    savings_rate = ((income - expenses) / income * 100) if income > 0 else 0
    st.metric("Savings Rate", f"{savings_rate:.1f}%")
with col3:
    months_to_goal = savings_goal / (income - expenses) if income > expenses else float('inf')
    st.metric("Months to Goal", f"{months_to_goal:.1f}" if months_to_goal != float('inf') else "∞")

# Chat interface
st.header("💬 Chat with Finance Assistant")

chat_container = st.container()
user_input = st.text_input("Type your financial question here:", key="user_input")

if st.button("Send") and user_input:
    # Add user message to history
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    # Get AI response (try Watson first, then HuggingFace, then fallback)
    ai_response = None
    
    if st.session_state.ai_clients['watson_connected']:
        ai_response = get_watson_response(user_input, st.session_state.user_data)
    
    if not ai_response and st.session_state.ai_clients['huggingface_connected']:
        ai_response = get_huggingface_response(user_input, st.session_state.user_data)
    
    if not ai_response:
        ai_response = get_fallback_response(user_input, st.session_state.user_data)
    
    st.session_state.chat_history.append({"role": "assistant", "content": ai_response})

# Display chat history
with chat_container:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(f'<div class="user-message">👤 {message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-message">🤖 {message["content"]}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Financial tips section
st.header("💡 Smart Financial Tips")
tips = [
    "🛡️ Emergency fund: Maintain 3-6 months of living expenses in liquid assets",
    "📈 Maximize employer retirement matching - it's free money!",
    "🌐 Diversify across asset classes: stocks, bonds, real estate, commodities",
    "🔍 Review portfolio quarterly and rebalance annually",
    "💰 Take advantage of tax-advantaged accounts (401k, IRA, HSA)",
    "🎯 Set SMART financial goals: Specific, Measurable, Achievable, Relevant, Time-bound",
    "📊 Automate savings and investments to maintain discipline"
]

for tip in tips:
    st.write(f"• {tip}")

# Run the app
if __name__ == "__main__":
    pass