import streamlit as st

from modelia.prediction import list_saved_models
from modelia.session import DONE, NOT_YET, READY, next_step, workflow_steps

BADGES = {
    DONE: {"icon": ":material/check:", "color": "green"},
    READY: {"icon": ":material/arrow_forward:", "color": "blue"},
    NOT_YET: {"icon": ":material/schedule:", "color": "gray"},
}

st.title("Modelia")
st.subheader("From Data to Intelligence.")
st.write(
    "Upload a table of data, explore it, train Machine Learning models, compare them, "
    "understand their decisions and use the best one to make predictions — without writing code."
)

steps = workflow_steps(saved_models=len(list_saved_models()))

# ---------- Next step ----------
upcoming = next_step(steps)
if upcoming is not None:
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        st.markdown(f"**Next step:** {upcoming['title'].lower()}")
        st.page_link(upcoming["page"], label=f"Go to {upcoming['title'].lower()}", icon=upcoming["icon"])
else:
    st.success("Every step is done. Evaluate, explain or use your models.")

# ---------- Workflow ----------
st.subheader("Workflow")
for number, step in enumerate(steps, start=1):
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        # The badge shows the status with an icon AND a word, not only a color
        st.badge(step["status"], **BADGES[step["status"]])
        st.page_link(
            step["page"],
            label=f"{number}. {step['title']}",
            icon=step["icon"],
            disabled=step["status"] == NOT_YET,
        )
        st.caption(step["detail"])

st.caption(
    "Example dataset: `data/bank-full.csv` (UCI Bank Marketing) — predict whether a client "
    "subscribes to a term deposit (column `y`)."
)
