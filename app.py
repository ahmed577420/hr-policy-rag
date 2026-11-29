"""Streamlit UI: sends the user's question to the FastAPI server."""
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="HR Policy Assistant", page_icon="📄")
st.title("📄 HR Policy Assistant")
st.write("Ask a question about the HR Policy document.")
st.caption("Answers are generated using the document. Please check the source context.")

with st.form("question_form"):
    question = st.text_input("Your question", placeholder="Can I work from home?")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Looking for the answer..."):
            try:
                response = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=180)
                if response.ok:
                    result = response.json()
                    st.subheader("Answer")
                    st.write(result["answer"])
                    with st.expander("Show retrieved context"):
                        st.write(result["context"])
                else:
                    st.error(f"API error ({response.status_code}): {response.json().get('detail', 'Unknown error')}")
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to FastAPI. Check that the API is running and API_URL is correct.")
            except requests.exceptions.Timeout:
                st.error("The request timed out. The model may still be loading; try again.")
            except (ValueError, KeyError):
                st.error("The API returned an unexpected response. Check its logs.")
