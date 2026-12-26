
import streamlit as st

from rag import answer, build_store, data_version

st.set_page_config(
    page_title="Company Policy Assistant",
    page_icon="📘"
)

st.title("📘 Company Policy Assistant")


@st.cache_resource(show_spinner="Indexing policies...")
def get_store(version):
    return build_store(version)


try:
    store = get_store(data_version())
except Exception as e:
    st.error(f"Could not load policies: {e}")
    st.stop()

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    if st.button("Clear chat"):
        messages.clear()
        st.rerun()

for m in messages:
    st.chat_message(m["role"]).markdown(m["content"])

if question := st.chat_input("Ask about company policy"):
    st.chat_message("user").markdown(question)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(answer(store, question, messages))

            messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply}
            ]

        except Exception as e:
            st.error(f"Gemini request failed: {e}")

