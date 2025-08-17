import streamlit as st
from langchain_groq.chat_models import ChatGroq
from langchain.chains.llm import LLMChain
from langchain.chains.llm_math.base import LLMMathChain
from langchain.prompts import PromptTemplate
from langchain.agents.agent_types import AgentType
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.callbacks import StreamlitCallbackHandler
from langchain.agents import Tool, initialize_agent
import os
from dotenv import load_dotenv

# Initialize API key
load_dotenv()
grok_api_key = os.getenv('GROQ_API_KEY')

# Streamlit UI setup
st.set_page_config(page_title='Text to Math Problem Solver & Data Search Assistant', page_icon='🚀', layout='centered', initial_sidebar_state='auto')
st.markdown('<h1 style="text-align:center; color:#4F8BF9;">LangChain: Text to Math Problem Solver Using Google Gemma</h1>', unsafe_allow_html=True)
st.markdown('<h3 style="text-align:center; color:#333;">Ask any math or logic question and see how the AI thinks!</h3>', unsafe_allow_html=True)
st.markdown('---')

llm = ChatGroq(model='gemma2-9b-it', api_key=grok_api_key)

# Tools
wiki_wrapper = WikipediaAPIWrapper()
wiki_tool = Tool(
    name='Wikipedia',
    func=wiki_wrapper.run,
    description='Search Wikipedia for information on topics.'
)

math_chain = LLMMathChain.from_llm(llm=llm)
calculator_tool = Tool(
    name='Calculator',
    func=math_chain.run,
    description='Solve mathematical expressions.'
)

prompt_template = PromptTemplate(
    input_variables=['question'],
    template='''\
You are an agent tasked with solving mathematical questions. Logically arrive at the solution and provide a detailed, point-wise explanation for the question below:

Question: {question}
'''
)

llm_chain = LLMChain(llm=llm, prompt=prompt_template)
reasoning_tool = Tool(
    name='Reasoning Tool',
    func=llm_chain.run,
    description='Answer logic-based and reasoning questions.'
)

# Agent initialization
assitant_agent = initialize_agent(
    tools=[wiki_tool, calculator_tool, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_error=True,
    max_iterations=5,  # Limit the number of tool calls to prevent infinite loops
    early_stopping_method="generate"  # Stop if agent can't make progress
)

if 'messages' not in st.session_state:
    st.session_state['messages'] = [
        {'role': 'assistant', 'content': '👋 Hi! I am a math chatbot who can answer all your math and logic questions. Try me!'}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg['role']).write(msg['content'])

# Main input area
st.markdown('---')
question = st.text_area('Enter Your Question Here:', placeholder='e.g. What is the derivative of x^2? or Who discovered gravity?', height=80)

if st.button('Find My Answer', use_container_width=True):
    if not question.strip():
        st.warning('Please enter a question to get started.')
    else:
        st.session_state.messages.append({'role': 'user', 'content': question})
        st.chat_message('user').write(question)
        with st.spinner('Thinking... The model is reasoning step-by-step.'):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=True)
            try:
                response = assitant_agent.run(question, callbacks=[st_cb])
            except Exception as e:
                response = f"Error: {e} (Try rephrasing your question or ask something else.)"
            st.session_state.messages.append({'role': 'assistant', 'content': response})
            st.write('#### Model Response:')
            st.success(response)

st.markdown('---')
st.markdown('<div style="text-align:center; color:#888;">Made with LangChain, Groq, and Streamlit.</div>', unsafe_allow_html=True)
