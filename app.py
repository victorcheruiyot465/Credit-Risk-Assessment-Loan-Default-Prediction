import os
import streamlit as st
import pandas as pd
from src.data import load_data
from src.modeling import train_evaluate

st.set_page_config(page_title="Credit Risk Model Lab",page_icon="◇",layout="wide")
st.markdown("<style>.stApp{background:#10151d;color:#f2eee2}[data-testid=stSidebar]{background:#171d27}div[data-testid=stMetric]{background:#1b222d;padding:14px;border:1px solid #363c47;border-radius:10px}.stButton>button{background:#d8b75a;color:#15191f;font-weight:700}</style>",unsafe_allow_html=True)
st.title("Credit Risk Model Lab")
st.caption("Inspect a synthetic borrower dataset and compare two baseline classifiers.")
st.error("Educational demonstration only. Do not use these scores for lending, eligibility, pricing, or other decisions about people.",icon="⚠️")
with st.sidebar:
    st.header("Experiment")
    seed=st.number_input("Random seed",0,99999,42)
    run=st.button("Run model comparison",use_container_width=True)
if run or "credit_result" not in st.session_state:
    with st.spinner("Loading demo records and evaluating baseline models..."):
        df=load_data(os.getenv("LOAN_DATA"))
        fitted,rows,X_test,y_test=train_evaluate(df,seed=int(seed))
        st.session_state["credit_result"]={"rows":rows,"count":len(df),"columns":list(df.columns)}
        st.session_state["credit_frame"]=df
rows=st.session_state["credit_result"]["rows"]
best=max(rows,key=lambda r:r["roc_auc"])
a,b,c,d=st.columns(4)
a.metric("Best holdout ROC-AUC",f"{best['roc_auc']:.3f}")
b.metric("Precision",f"{best['precision']:.1%}")
c.metric("Recall",f"{best['recall']:.1%}")
d.metric("F1",f"{best['f1']:.3f}")
st.subheader("Model comparison")
comparison=pd.DataFrame(rows).set_index("model")[["roc_auc","precision","recall","f1"]]
st.bar_chart(comparison)
st.dataframe(pd.DataFrame(rows).drop(columns="tn_fp_fn_tp"),use_container_width=True)
with st.expander("Demo data"):
    st.dataframe(st.session_state["credit_frame"].head(25),use_container_width=True)
    st.caption("The source project can load a CSV through LOAN_DATA. Remove direct identifiers and use only properly governed data.")
