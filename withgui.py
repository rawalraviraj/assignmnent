import os
import streamlit as st
from dotenv import load_dotenv
from crewai import Agent, Task, Crew , LLM


# Load environment variables
load_dotenv()

# Initialize Gemini 3 Flash Preview
llm = LLM(
    model="gemini/gemini-3-flash-preview",
    temperature=0.7
)

# Create Blog Writer Agent
blog_writer = Agent(
    role="Expert Blog Writer",
    goal="Generate high-quality blog posts based on user inputs.",
    backstory="Professional content writer skilled in multiple tones and formats.",
    llm=llm,
    verbose=False
)

def generate_blog(topic: str, length: str, tone: str):

    task = Task(
        description=f"""
        Write a complete blog post.

        Topic: {topic}
        Length: {length}
        Tone: {tone}

        Requirements:
        - Clear introduction
        - Organized headings
        - Engaging flow
        - Strong conclusion
        - Follow tone strictly
        - Output in markdown format
        """,
        expected_output="A complete formatted blog post.",
        agent=blog_writer
    )

    crew = Crew(
        agents=[blog_writer],
        tasks=[task],
        verbose=False
    )

    return crew.kickoff()


# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(page_title="AI Blog Generator", layout="centered")

st.title("AI Blog Generator")

topic = st.text_input("Enter Topic")

length = st.text_input("Enter Length (e.g., 800 words)")

tone = st.selectbox(
    "Select Tone",
    ["Formal", "Friendly", "Professional", "Sarcastic", "Technical", "Casual"]
)

if st.button("Generate Blog"):

    if topic and length and tone:
        with st.spinner("Generating blog..."):
            blog = generate_blog(topic, length, tone)

        st.text_area(
            "Generated Blog",
            value=blog,
            height=400
        )
    else:
        st.warning("Please fill all fields.")