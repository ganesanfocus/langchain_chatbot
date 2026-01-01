import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

# CORRECT IMPORT FOR MEMORY
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ------------------------
# ENV
# ------------------------
load_dotenv()

# ------------------------
# LOAD DOCUMENT
# ------------------------
loader = PyPDFLoader("docs/css229_main_lecture.pdf")
docs = loader.load()

# ------------------------
# SPLIT
# ------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=150
)
chunks = splitter.split_documents(docs)

# ------------------------
# VECTOR DB
# ------------------------
embedding = OpenAIEmbeddings()

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="./chroma_db"
)

retriever = vectordb.as_retriever(search_kwargs={"k": 4})

# ------------------------
# LLM
# ------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ------------------------
# PROMPT WITH HISTORY
# ------------------------
contextualize_q_system_prompt = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = contextualize_q_prompt | llm | retriever

qa_system_prompt = """You are an assistant for question-answering tasks. \
Use the following pieces of retrieved context to answer the question. \
If you don't know the answer, just say that you don't know. \

{context}"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ------------------------
# CREATE CHAIN
# ------------------------
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# ------------------------
# MEMORY STORE
# ------------------------
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# ------------------------
# ASK QUESTIONS
# ------------------------
config = {"configurable": {"session_id": "abc123"}}

print("=" * 60)
print("Q1: What are major topics for this class?")
print("=" * 60)
result1 = conversational_rag_chain.invoke(
    {"input": "What are major topics for this class?"},
    config=config
)
print(result1["answer"])
print()

print("=" * 60)
print("Q2: Explain probability in detail.")
print("=" * 60)
result2 = conversational_rag_chain.invoke(
    {"input": "Explain probability in detail."},
    config=config
)
print(result2["answer"])
print()

print("=" * 60)
print("Q3: Is it important for exams?")
print("=" * 60)
result3 = conversational_rag_chain.invoke(
    {"input": "Is it important for exams?"},
    config=config
)
print(result3["answer"])
print()