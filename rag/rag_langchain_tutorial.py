# import os # Used for environment variables
import uuid
from pathlib import Path

# import openai # Used in commented code block
from chromadb.config import Settings
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.chains.retrieval import create_retrieval_chain
from langchain.memory import ConversationBufferMemory  # WILL BE DEPRECATED
from langchain.prompts import ChatPromptTemplate
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter

# from langchain_community.vectorstores import Chroma  # DEPRECATED
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_openai import (
    OpenAI,  # Used in commented code block
    OpenAIEmbeddings,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph


def main():
    # SET INITIAL CONFIGS
    # dotenv.load_dotenv()
    # openai.api_key = os.getenv("OPENAI_API_KEY")

    # DOCUMENT LOADING

    # Single PDF file loading
    test_pdf_path = Path("docs/test_doc.pdf")
    if not test_pdf_path.exists():
        raise FileNotFoundError(f"Test PDF file not found at {test_pdf_path}")

    loader = PyPDFLoader(test_pdf_path)
    loaded_doc = loader.load()

    print(f"Loaded document with {len(loaded_doc)} pages.\n\n")
    print(f"First page content: {loaded_doc[0].page_content[:100]}...\n\n")

    # # Directory loading
    # test_pdf_dir_path = Path("docs/")
    # for pdf_file in test_pdf_dir_path.glob("*.pdf"):
    #     if not pdf_file.exists():
    #         raise FileNotFoundError(f"PDF file not found at {pdf_file}")

    # directory_loader = PyPDFDirectoryLoader(test_pdf_dir_path)
    # loaded_docs = directory_loader.load()
    # print(f"Loaded {len(loaded_docs)} documents from directory.\n")

    # for i, doc in enumerate(loaded_docs):  # Display first 3 documents
    #     print(f"Document {i + 1} has {len(doc.page_content)} characters.")
    #     if doc.page_content:
    #         print(f"First 100 characters: {doc.page_content[:100]}...\n")

    # DOCUMENT SPLITTING

    # Single document splitting
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    splitted_chunks = splitter.split_documents(documents=loaded_doc)

    print(f"Document split into {len(splitted_chunks)} chunks.\n\n")
    print(f"First chunk content: {splitted_chunks[0].page_content[:100]}...\n")

    # # Directory document splitting
    # splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    # splitted_chunks = splitter.split_documents(documents=loaded_docs)

    # print(f"Directory documents split into {len(splitted_chunks)} chunks.\n\n")
    # print(f"First chunk of directory content: {splitted_chunks[0].page_content[:100]}...\n")

    # EMBEDDING

    # # Real embedding example (commented out to avoid API calls)
    # embedding_openai = OpenAIEmbeddings()
    # embedded_chunk = embedding_openai.embed_query(splitted_chunks[0].page_content)
    # print(f"First chunk embedded: {embedded_chunk[:10]}...")

    # # Fake embedding for testing
    # embedding_fake = FakeEmbeddings(size=1000)

    # USE local model with ollama to generate embeddings
    embedding_local_model: str = "nomic-embed-text"
    embedding_local = OllamaEmbeddings(
        model=embedding_local_model,
    )

    # # VECTOR STORES

    path_to_db_str: str = "db/system_design/"
    path_to_db = Path(path_to_db_str)
    path_to_db.mkdir(parents=True, exist_ok=True)

    vectorestore_settings = Settings(
        anonymized_telemetry=False,  # disable telemetry
        # your other settings here, for example
        persist_directory=path_to_db_str,
    )

    vector_storage = Chroma.from_documents(
        documents=splitted_chunks,
        # embedding=embedding_fake,
        # embedding=embedding_openai,
        embedding=embedding_local,
        # collection_name="system_design_test",
        collection_name="local_embedding_test",
        client_settings=vectorestore_settings,
    )

    print(f"Database created with {len(vector_storage.get())} documents.\n\n")

    # RETRIEVAL

    # # Similarity search
    # similarity_question = "What is Latency?"
    # similarity_response = vector_storage.similarity_search(similarity_question, k=3)
    # answer = similarity_response[0].page_content.strip().replace("\n", " ")
    # print(f"Response to the question '{similarity_question}': {answer[:1500]}...\n")

    # # Maximum marginal relevance (MMR) search
    # # MMR strives to achieve both relevance to the query and diversity among the results
    # mmr_question: str = "What is Latency?"
    # mmr_response = vector_storage.max_marginal_relevance_search(query=mmr_question, k=3, fetch_k=8)
    # mmr_answer = mmr_response[0].page_content.strip().replace("\n", " ")
    # print(f"MMR Response to the question '{mmr_question}': {mmr_answer[:1500]}...\n")

    # # WORK WITH METADATA
    # print(f"Similarity Response Metadata: {similarity_response[0].metadata}\n")
    # print(f"MMR Response Metadata: {mmr_response[0].metadata}\n")

    # Addressing Specificity: working with metadata using self-query retriever
    metadata_field_info = [
        AttributeInfo(
            name="source",
            description="The document the chunk is from, should be one of `docs/test_doc.pdf` or `docs/system_design/`",
            type="string",
        ),
        AttributeInfo(
            name="page_number",
            description="The page number of the document the chunk is from.",
            type="integer",
        ),
    ]

    document_content_description = "A document containing information about system design principles, including latency, throughput, and scalability."

    # # DIFFERENT LLM USAGE

    # Use local model with ollama
    LOCAL_MODEL: str = "mistral"
    llm = OllamaLLM(
        model=LOCAL_MODEL,
        temperature=0.0,
    )

    # Use internet based paid OpenAI model
    # llm = OpenAI(
    #     model_name="gpt-3.5-turbo",
    #     temperature=0.0,
    #     max_tokens=500,
    # )

    # # REASONING RETRIEVER

    # Retriever that uses vectorstore and llm to generate the vector store queries
    # reasoning_question: str = "What is Throughput?"

    # retriever = SelfQueryRetriever.from_llm(
    #     llm=llm,
    #     vectorstore=vector_storage,
    #     document_contents=document_content_description,
    #     metadata_field_info=metadata_field_info,
    #     verbose=True,
    # )

    # retriever_response = retriever.invoke(reasoning_question)

    # for i, doc in enumerate(retriever_response):
    #     print(f"\nRetrieved Document {i + 1}:")
    #     print(f"Source: {doc.metadata.get('source')}")
    #     print(f"Page Number: {doc.metadata.get('page')}")
    #     print(f"Content: {doc.page_content[:100]}...\n")

    # # ADDITIONAL TRICKS: COMPRESSION

    # Passing the full document through your application can lead to more expensive LLM calls and poorer responses.
    # Contextual compression is meant to fix this.

    # compressed_question: str = "What is Latency?"

    # compressor = LLMChainExtractor.from_llm(llm=llm)
    # compression_retriever = ContextualCompressionRetriever(
    #     base_compressor=compressor, base_retriever=vector_storage.as_retriever()
    # )

    # compressed_docs = compression_retriever.invoke(compressed_question)

    # for i, doc in enumerate(compressed_docs):
    #     print(f"\nRetrieved Document {i + 1}:")
    #     print(f"Source: {doc.metadata.get('source')}")
    #     print(f"Page Number: {doc.metadata.get('page')}")
    #     print(f"Content: {doc.page_content[:100]}...\n")

    # # COMBINING VARIOUS TECHNIQUES

    # compressed_mmr_question: str = "What is Latency?"
    # compressor_for_mmr = LLMChainExtractor.from_llm(llm=llm)

    # compression_retriever_with_mmr: ContextualCompressionRetriever = ContextualCompressionRetriever(
    #     base_compressor=compressor_for_mmr,
    #     base_retriever=vector_storage.as_retriever(search_type="mmr"),
    # )
    # compressed_mmr_docs = compression_retriever_with_mmr.invoke(compressed_mmr_question)

    # for i, doc in enumerate(compressed_mmr_docs):
    #     print(f"\nRetrieved Document {i + 1}:")
    #     print(f"Source: {doc.metadata.get('source')}")
    #     print(f"Page Number: {doc.metadata.get('page')}")
    #     print(f"Content: {doc.page_content[:500]}...\n")

    # QUESTION ANSWERING

    # Question prompt
    condense_question_template: str = """
        Given a chat history and the latest user question "
        which might reference context in the chat history, 
        formulate a standalone question which can be understood 
        without the chat history. Do NOT answer the question, 
        just reformulate it if needed and otherwise return it as is.
    """

    condense_question_prompt: ChatPromptTemplate = ChatPromptTemplate.from_messages(
        [
            ("system", condense_question_template),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
        ]
    )

    # Answer prompt
    base_answer_template: str = """
        You are an assistant for question-answering tasks.
        Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer. 
        Use three sentences maximum. Keep the answer as concise as possible. 
        Always say "thanks for asking!" at the end of the answer.
        \n\n
        {context}
    """

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", base_answer_template),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
        ]
    )

    # Set history-aware retriever
    history_aware_retriever = create_history_aware_retriever(
        llm=llm, retriever=vector_storage.as_retriever(), prompt=condense_question_prompt
    )

    # RAG chain with prompt and LLM
    rag_chain = create_stuff_documents_chain(llm=llm, prompt=answer_prompt)

    # Final retrieval + generation chain
    chat_rag_chain = create_retrieval_chain(
        retriever=history_aware_retriever, combine_docs_chain=rag_chain
    )

    # СHAT

    # # MEMORY

    # Setting up a memory to keep track of the conversation

    # !!! THIS CLASS WILL BE DEPRECATED, USE LANGGRAPH MemorySaver() INSTEAD

    # memory: ConversationBufferMemory = ConversationBufferMemory(
    #     memory_key="chat_history", return_messages=True
    # )

    # chat_history = memory.load_memory_variables({})["chat_history"]

    # chat_initial_question: str = "What is Latency?"
    # chat_followup_question: str = "Where it can exist?"

    # # Run the Question Answering chain with the question
    # chat_response = chat_rag_chain.invoke(
    #     {"input": chat_initial_question, "chat_history": chat_history}
    # )

    # print("\n\n")
    # # print(f"Chat Response: {chat_response}\n")
    # print(f"Chat Question: {chat_response.get('input')}\n")
    # print(f"Chat History: {chat_response.get('chat_history')}\n")
    # # print(f"Chat Context: {chat_response.get('context')}\n")
    # print(f"Chat Answer: {chat_response.get('answer')}\n")

    # # Follow-up question WITHOUT updating chat memory
    # chat_followup_response = chat_rag_chain.invoke(
    #     {"input": chat_followup_question, "chat_history": chat_history}
    # )
    # print(f"Chat Follow-up Question: {chat_followup_response.get('input')}\n")
    # print(f"Chat Follow-up History: {chat_followup_response.get('chat_history')}\n")
    # print(f"Chat Follow-up Answer: {chat_followup_response.get('answer')}\n")

    # # Update chat memory with the latest question and answer
    # memory.chat_memory.add_user_message(chat_initial_question)
    # memory.chat_memory.add_ai_message(chat_response.get("answer"))

    # # Follow-up question
    # chat_with_memory_followup_response = chat_rag_chain.invoke(
    #     {"input": chat_followup_question, "chat_history": chat_history}
    # )

    # print(
    #     f"Chat with Memory Follow-up Question: {chat_with_memory_followup_response.get('input')}\n"
    # )
    # print(
    #     f"Chat with Memory Follow-up History: {chat_with_memory_followup_response.get('chat_history')}\n"
    # )
    # print(
    #     f"Chat with Memory Follow-up Answer: {chat_with_memory_followup_response.get('answer')}\n"
    # )

    # # REFACTORED CHAT WITH NEW MEMORY WORKFLOW USING LANGGRAPH MemorySaver() CLASS AND StateGraph()

    # Define a new graph
    graph: StateGraph = StateGraph(state_schema=MessagesState)

    # Define the function that calls the model
    def chat_node(state: MessagesState):
        user_input = state["messages"][-1].content  # last message from user
        response = chat_rag_chain.invoke({"input": user_input, "chat_history": state["messages"]})
        return {"messages": state["messages"] + [AIMessage(content=response["answer"])]}

    # Define the two nodes we will cycle between
    graph.add_node("chat", chat_node)
    graph.set_entry_point("chat")
    graph.add_edge("chat", END)

    # Adding memory is straight forward in langgraph!
    memory_saver: MemorySaver = MemorySaver()

    app = graph.compile(checkpointer=memory_saver)

    # # USAGE
    initial_question = "What is Latency?"
    followup_question = "Where can it exist?"

    # The thread id is a unique key that identifies this particular conversation.
    # We'll just generate a random uuid here.
    # This enables a single application to manage conversations among multiple users.
    thread_id: uuid.UUID = uuid.uuid4()
    config: dict = {"configurable": {"thread_id": thread_id}}

    # Initial Question
    result = app.invoke(
        input={"messages": [HumanMessage(content=initial_question)]},
        config=config,
    )
    print(f"\nInitial Question: {initial_question}\n")
    print(f"Initial Answer: {result['messages'][-1].content}\n")

    # Follow-up Question (history is automatically remembered via MemorySaver)
    result = app.invoke(
        input={"messages": [HumanMessage(content=followup_question)]},
        config=config,
    )
    print(f"Follow-up Question: {followup_question}\n")
    print(f"Follow-up Answer: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
