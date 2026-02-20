import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew , LLM


# Load environment variables
load_dotenv()

# Initialize Gemini 3 Flash Preview model
llm = LLM(
    model="gemini/gemini-3-flash-preview",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7
)

# Create Blog Writer Agent
blog_writer = Agent(
    role="Expert Blog Writer",
    goal="Generate high-quality, structured blog posts based on user requirements.",
    backstory=(
        "You are a professional content writer skilled in adapting tone "
        "and structure according to specific instructions."
    ),
    llm=llm,
    verbose=True
)

def generate_blog(topic: str, length: str, tone: str):

    blog_task = Task(
        description=f"""
        Write a complete blog post with the following details:

        Topic: {topic}
        Length: {length}
        Tone: {tone}

        Requirements:
        - Clear introduction
        - Organized headings and subheadings
        - Engaging and coherent structure
        - Proper conclusion
        - Follow the requested tone strictly
        - Approximate the requested length
        - Output in markdown format
        """,
        expected_output="A fully formatted markdown blog post.",
        agent=blog_writer
    )

    crew = Crew(
        agents=[blog_writer],
        tasks=[blog_task],
        verbose=True
    )

    result = crew.kickoff()
    return result


if __name__ == "__main__":
    topic = input("Enter topic name: ")
    length = input("Enter desired length (e.g., 800 words): ")
    tone = input("Enter tone (formal, sarcastic, friendly, etc.): ")

    blog = generate_blog(topic, length, tone)
    print("\nGenerated Blog:\n")
    print(blog)