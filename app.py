# from langchain_community.tools import  DuckDuckGoSearchRun
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_groq import ChatGroq
# from langchain_core.runnables import RunnableParallel
# import streamlit as st
# import os 
# from dotenv import load_dotenv
# load_dotenv()
# grok_api_key = os.getenv("GROK_API_KEY")

# st.set_page_config(page_title="AI content agent",layout="wide")
# st.title("AI research & Social media agent")
# grok_api_key =st.sidebar.text_input("Grok api key",type="password")
# topic =st.text_input("Enter a topic to search")

# if st.button("Run Agent"):
#     st.write("Running agent for :",topic)



# search = DuckDuckGoSearchRun()
# result = search.invoke("when was apj abdul kalam was born")
# # print(result)


# # model = ChatOllama(model="llama3.2", temperature=0.3)
# model =ChatGroq(model="llama-3.1-8b-instant",api_key = grok_api_key)

# sumarization_prompt = PromptTemplate.from_template("""you are a helpfull research assistant
# summarize into 4-5 clear bullet points: {content}""")

# summarization_chain = sumarization_prompt | model | StrOutputParser()

# summary = summarization_chain.invoke({"content":"brief about apj abdul kalam"})
# # print(f"Summarization: {summary}")


# Linkedin_post_prompt = PromptTemplate.from_template("""
# Write a proffesional linkedin post from these summary include relevant hashtag:{summary}""")

# twitter_post_prompt = PromptTemplate.from_template("""
# Write a twitter post under 280 characters.
# make it punchy, use emojis/hashtag : {summary}""")

# facebook_post_prompt = PromptTemplate.from_template("""
# write a friendly, conversational facebook post""")

# linkedin_chain = Linkedin_post_prompt|model|StrOutputParser()
# twitter_chain = twitter_post_prompt|model|StrOutputParser()
# facebook_chain = facebook_post_prompt |model|StrOutputParser()

# parallel_chains = RunnableParallel({
#      "LinkedIn":linkedin_chain,
#      "Twittter":twitter_chain,
#      "Facebook":facebook_chain
# })

# draft = parallel_chains.invoke({"summary":summary})
# print(draft)

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Content Agent", layout="wide")
st.title("AI Research & Social Media Agent")

# Sidebar API key
grok_api_key = st.sidebar.text_input("Grok API Key", type="password")

# Topic input
topic = st.text_input("Enter a topic to search")

if st.button("Run Agent"):

    if not grok_api_key:
        st.error("Please enter Grok API Key")
        st.stop()

    if not topic:
        st.error("Please enter a topic")
        st.stop()

    st.info(f"Running agent for: {topic}")

    # Search
    search = DuckDuckGoSearchRun()
    result = search.invoke(topic)

    # Model
    model = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=grok_api_key
    )
#     Summarize into 4-5 clear bullet points:
    # Summarization
    summarization_prompt = PromptTemplate.from_template(
        """You are a helpful research assistant.
        Summarize into 5 insightful, data-backed bullet points.
        Focus on practical insights and industry impact.:
        {content}"""
    )

    summarization_chain = summarization_prompt | model | StrOutputParser()
    summary = summarization_chain.invoke({"content": result})

    st.subheader("🔎 Research Summary")
    st.write(summary)

    # Social Media Prompts
    linkedin_prompt = PromptTemplate.from_template(
        """Write a professional LinkedIn post from this summary.
        Include relevant hashtags:
        {summary}"""
    )

    twitter_prompt = PromptTemplate.from_template(
        """Write a Twitter post under 280 characters.
        Make it punchy, use emojis and hashtags:
        {summary}"""
    )

    facebook_prompt = PromptTemplate.from_template(
        """Write a friendly, conversational Facebook post from:
        {summary}"""
    )

    linkedin_chain = linkedin_prompt | model | StrOutputParser()
    twitter_chain = twitter_prompt | model | StrOutputParser()
    facebook_chain = facebook_prompt | model | StrOutputParser()

    parallel_chains = RunnableParallel({
        "LinkedIn": linkedin_chain,
        "Twitter": twitter_chain,
        "Facebook": facebook_chain
    })

    draft = parallel_chains.invoke({"summary": summary})

    st.subheader("📱 Social Media Posts")

    st.markdown("### 🔵 LinkedIn")
    st.write(draft["LinkedIn"])

    st.markdown("### 🐦 Twitter")
    st.write(draft["Twitter"])

    st.markdown("### 📘 Facebook")
    st.write(draft["Facebook"])
