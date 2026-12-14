import streamlit as st
from data import ROOT,load_data,clean
from engine import Engine
import shutil
st.set_page_config(page_title="StackLens AI",layout="wide")
st.title("StackLens AI")
st.caption("Programming question tags and answer retrieval")
path=ROOT/"data/stack.zip"
if not path.exists() and not all((path.parent/n).exists() for n in ('Questions.csv','Answers.csv','Tags.csv')):
    upload=st.file_uploader("StackSample ZIP (Questions.csv, Answers.csv, Tags.csv)",type="zip")
    if upload is None: st.stop()
    path.parent.mkdir(exist_ok=True)
    with path.open("wb") as f: shutil.copyfileobj(upload,f)
@st.cache_resource
def fit(size,stamp):
    train,val,test,labels=load_data(path,size)
    return Engine(train,labels),len(train)
size=st.sidebar.number_input("Maximum questions to read",min_value=5000,max_value=100000,value=30000,step=5000)
try:
    with st.spinner("Preparing corpus and training classifier..."):
        model,count=fit(size,max(f.stat().st_mtime_ns for f in path.parent.iterdir() if f.is_file()))
except Exception as e:
    st.error(str(e))
    st.stop()
st.sidebar.metric("Indexed training questions",count)
title=st.text_input("Question title")
body=st.text_area("Details and code",height=220)
if st.button("Find tags and answers",type="primary"):
    query=clean(title+" "+body)
    if not query: st.warning("Enter a question.")
    else:
        pred,scores=model.predict([query])
        tags=model.labels.inverse_transform(pred)[0]
        st.subheader("Suggested tags")
        st.write(", ".join(tags) or "No confident tag")
        st.subheader("Related questions and highest-scored answers")
        for row,score in model.retrieve(query):
            with st.expander(f"{row.title} | cosine {score:.3f}",expanded=True):
                st.write(clean(row.answer))
                st.write(f"Answer score: {row.answer_score}")
                st.markdown(f"[Original Stack Overflow question](https://stackoverflow.com/questions/{row.Id})")
                st.markdown(f"[Original answer](https://stackoverflow.com/a/{row.answer_id})")
