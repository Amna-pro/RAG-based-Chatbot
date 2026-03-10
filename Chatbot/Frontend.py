#to run this file use "streamlit run Frontend.py"


from rag_pipeline import answer_query,retrieve_docs,llm_model
import streamlit as st
#step 1 setup where we upload a file
upload_file=st.file_uploader("Dear user Kindly Upload your PDF file", type="pdf",accept_multiple_files=False)

#step 2 now set up where we ask q
user_query =st.text_area("Enter your prompt :",height=200,placeholder ="Ask Anything!")
#step 3 :  now we create a button , that hit by user after enter a query
ask_question=st.button("Ask AI Laywer")


if ask_question:
    if upload_file:
        st.chat_message("user").write(user_query)  # if file is upload by user , and than user also ask query show than give this dummy response

        retrieved_docs = retrieve_docs(user_query)
        response = answer_query(documents=retrieved_docs, model=llm_model, query=user_query)

        st.chat_message("AI Laywer").write(response)
    else:
        st.error("Kindly upload a valid PDF file ")
