import streamlit as st

st.set_page_config(page_title="Theory of Baby", page_icon="👶", layout="centered")

st.title("Theory of Baby")
st.write("Welcome to the Theory of Baby app!")

st.header("About")
st.write(
    "This is a Streamlit application for the Theory of Baby project. "
    "More features coming soon!"
)

name = st.text_input("Enter your name:")
if name:
    st.success(f"Hello, {name}! Welcome to Theory of Baby.")
