
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_core import documents
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
# now we creeate a directory , when a user upload raw pdf , we create a backend when user upload a file at front end it save at back end

#step 1 Upload and load raw files
pdfs_directory ='pdfs/'
def upload_pdf(file):# it act when user upload file , it save in our directory asits
    with open (pdfs_directory + file,'wb') as f:
        f.write(file.getbuffer())
    pass
def load_pdf(file_path):# to load text that is inside these files
    loader=PDFPlumberLoader(file_path) #help to extract data
    documents=loader.load()
    return documents
#For testing Purpose

file_path='eng.pdf'
documents=load_pdf(file_path)
print(len(documents) )  # that is length of pages

#Create Chunks
def create_chunks(documents):
    #now we erite code that convert our doc into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,#for specfic answer chynk size small
        chunk_overlap=200,# aga or picha wala kitna words ayain
        add_start_index=True

    )

    text_chunks=text_splitter.split_documents(documents)
    return text_chunks


text_chunks=create_chunks(documents)
print('create_chunks:',len(text_chunks))
#step2  create chunks
#step3    setup Embedding Model


ollama_model_name="deepseek-r1:1.5b"
def get_embedding_model(ollama_model_name):
    embedding=OllamaEmbeddings(model=ollama_model_name)
    return embedding
# step4:  Indexing

FAISS_DB_PATH="vectorstore/db_faiss"
faiss_db=FAISS.from_documents(text_chunks,get_embedding_model(ollama_model_name))
faiss_db.save_local(FAISS_DB_PATH)
