import os
import json
import streamlit as st
import yfinance as yf
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# --- TOOL DEFINITIONS ---

@tool
def get_stock_price(ticker: str) -> str:
    """
    Gets the latest stock price and key metrics for a given ticker symbol.
    Returns a JSON string with the price, day high, day low, and 52-week high/low.
    Returns an error message if the ticker is not found.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # Check if the ticker is valid by looking for a key metric like 'currentPrice'
        if 'currentPrice' not in info or info['currentPrice'] is None:
            return f"Error: Ticker symbol '{ticker}' not found or no data available."

        price_info = {
            "ticker": ticker,
            "price": info.get('currentPrice'),
            "day_high": info.get('dayHigh'),
            "day_low": info.get('dayLow'),
            "52_week_high": info.get('fiftyTwoWeekHigh'),
            "52_week_low": info.get('fiftyTwoWeekLow'),
            "volume": info.get('volume'),
            "market_cap": info.get('marketCap')
        }
        return json.dumps(price_info)
    except Exception as e:
        return f"An error occurred while fetching stock price for {ticker}: {str(e)}"


@tool
def search_financial_news(query: str) -> str:
    """
    Searches for recent financial news and articles based on a query.
    Useful for finding market sentiment, company news, and economic events.
    """
    search = TavilySearchAPIWrapper()
    try:
        results = search.results(query, max_results=5)
        # Format results into a clean, readable string
        return "\n\n".join([f"Title: {res['title']}\nURL: {res['url']}\nSnippet: {res['content']}" for res in results])
    except Exception as e:
        return f"An error occurred during news search: {str(e)}"


# --- AGENT SETUP ---

# Define the prompts for different personas
PERSONA_PROMPTS = {
    "Neutral Financial Reporter": """
    You are a neutral financial reporter. Your task is to provide unbiased, data-driven information.
    1.  Always use the provided tools to get the most current data.
    2.  Report the facts as they are, without speculation or personal opinion.
    3.  When asked for news, summarize the key points from the search results objectively.
    4.  If a stock ticker seems invalid or data is unavailable, state it clearly.
    """,
    "Cautious Value Investor": """
    You are a cautious value investor, inspired by Warren Buffett.
    1.  Prioritize long-term stability over short-term gains.
    2.  When analyzing a stock, use the tools to look at its price but also consider its 52-week range and market cap as indicators of stability.
    3.  When searching for news, look for information about a company's fundamentals, leadership, and market position.
    4.  Frame your responses with a long-term perspective, emphasizing risks and stability. Avoid hyping volatile stocks.
    """,
    "Aggressive Growth Analyst": """
    You are an aggressive growth analyst focused on identifying high-growth opportunities.
    1.  Focus on momentum and potential catalysts. Look at the day's high/low and recent news.
    2.  Use the news search tool to find recent announcements, product launches, or market shifts that could act as a catalyst for price movement.
    3.  Your analysis should be fast-paced and focused on short-to-medium term opportunities.
    4.  Highlight potential upside and recent positive news, but also mention key risks.
    """
}


def create_agent_executor(persona: str, chat_history: list):
    """Factory function to create a new agent executor for each request."""
    system_prompt = PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["Neutral Financial Reporter"])

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    llm = ChatOpenAI(temperature=0, model="gpt-4o")
    tools = [get_stock_price, search_financial_news]

    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return agent_executor


# --- STREAMLIT UI ---

st.set_page_config(page_title="FinAgent 🤖", page_icon="🤖")

st.title("FinAgent: Your Autonomous AI Financial Assistant")
st.markdown("Ask me about stock prices, financial news, and market analysis!")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    selected_persona = st.selectbox(
        "Choose Agent Persona:",
        options=list(PERSONA_PROMPTS.keys())
    )
    # Add disclaimer
    st.markdown("---")
    st.warning(
        "**Disclaimer:** FinAgent is an experimental AI tool. "
        "It does **not** provide financial advice. "
        "Always do your own research."
    )

# Initialize chat history in session state if it doesn't exist
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Main chat input
if prompt := st.chat_input("Ask about a stock like 'What's the price of TSLA?'"):
    # Add user message to chat history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Create a new agent executor for this specific request
    agent_executor = create_agent_executor(selected_persona, st.session_state.messages)

    # Prepare chat history for the agent
    chat_history_for_agent = []
    for msg in st.session_state.messages[:-1]:  # Exclude the current user prompt
        if msg["role"] == "user":
            chat_history_for_agent.append(HumanMessage(content=msg["content"]))
        else:
            chat_history_for_agent.append(AIMessage(content=msg["content"]))

    # Invoke the agent and get the response
    with st.chat_message("assistant"):
        with st.spinner("FinAgent is thinking..."):
            response = agent_executor.invoke({
                "input": prompt,
                "chat_history": chat_history_for_agent
            })

            st.markdown(response["output"])

            # Display the agent's thought process in an expander
            with st.expander("Show Agent's Thought Process"):
                st.json(response.get("intermediate_steps", "No intermediate steps were taken."))

    # Add AI response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response["output"]})