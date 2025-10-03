from langchain_ollama import  OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

data_frame = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
db_location = "./chroma_langchain_db"

# check if we already vectorised our data
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    # iterating on cvs file rows
    for i, row in data_frame.iterrows():
        # this is where we create a single entry for our db
        document = Document(
            # what we vectorize and what we are looking up. Therefore we add title and content together here
            page_content=row["Title"] + " " + row["Review"],
            # just aditional dating but wont be used for query
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(
    collection_name="restaurant_reviews",
    # if we dont do it we will just store this in memory
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)



retriver = vector_store.as_retriever(
    # how many keyword arguments will be searched
    search_kwargs={"k": 5}
)