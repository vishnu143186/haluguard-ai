import pandas as pd
import streamlit as st

from ui.common import get_settings, get_system, hero

system = get_system()
s = get_settings()
hero("📚 Document Management", "Upload PDFs, inspect how they were chunked, and manage the vector index.")

tab_up, tab_lib, tab_chunks = st.tabs(["Upload", "Library", "Chunk explorer"])

with tab_up:
    files = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
    c1, c2 = st.columns([1, 1])
    if c1.button("⚙️ Process uploaded PDFs", type="primary", disabled=not files):
        prog = st.progress(0.0)
        for i, f in enumerate(files):
            with st.spinner(f"Processing {f.name}…"):
                r = system.ingest_pdf(f.getvalue(), f.name, s)
            if r["status"] == "added":
                st.success(f"✔ {f.name}: {r['pages']} pages → {r['chunks']} chunks indexed")
            elif r["status"] == "duplicate":
                st.info(f"↺ {f.name} is already indexed (same SHA-256) — skipped")
            else:
                st.error(f"✖ {f.name}: {r['error']}")
            prog.progress((i + 1) / len(files))
    if c2.button("📥 Load the 4 sample PDFs"):
        with st.spinner("Indexing sample corpus…"):
            for r in system.load_sample_documents(s):
                (st.success if r["status"] == "added" else st.info)(f"{r['filename']}: {r['status']}")
    st.caption("Text is extracted with PyMuPDF page by page, split into sentence-aware chunks, embedded with "
               "all-MiniLM-L6-v2 and stored in a FAISS index on disk (`data/vector_store`). Scanned PDFs without "
               "a text layer are rejected (no OCR). Duplicate files are detected by content hash.")

with tab_lib:
    docs = list(system.store.documents.values())
    if not docs:
        st.info("No documents yet.")
    else:
        df = pd.DataFrame([{"Title": d["title"], "File": d["filename"], "Pages": d["num_pages"],
                            "Chunks": d["num_chunks"], "Added": d["added_at"], "ID": d["doc_id"]} for d in docs])
        st.dataframe(df, hide_index=True, use_container_width=True)
        c1, c2 = st.columns([2, 1])
        target = c1.selectbox("Select a document to delete", docs, format_func=lambda d: d["filename"])
        if c2.button("🗑️ Delete document", use_container_width=True):
            system.delete_document(target["doc_id"])
            st.success(f"Deleted {target['filename']}")
            st.rerun()
        with st.expander("Re-chunk all documents with new settings"):
            s.chunk_size = st.slider("Chunk size (characters)", 200, 1500, s.chunk_size, 50)
            s.chunk_overlap = st.slider("Overlap (sentences)", 0, 3, s.chunk_overlap)
            if st.button("Rebuild index"):
                with st.spinner("Re-chunking and re-embedding…"):
                    system.rebuild(s)
                st.success("Index rebuilt.")
                st.rerun()

with tab_chunks:
    docs = list(system.store.documents.values())
    if docs:
        d = st.selectbox("Document", docs, format_func=lambda d: d["filename"], key="chunk_doc")
        chunks = [c for c in system.store.chunks if c["doc_id"] == d["doc_id"]]
        st.caption(f"{len(chunks)} chunks · avg {sum(c['char_count'] for c in chunks) / len(chunks):.0f} characters")
        for c in chunks:
            with st.container(border=True):
                st.markdown(f"**Page {c['page']}** · `{c['chunk_id']}` · {c['char_count']} chars")
                st.write(c["text"])
    else:
        st.info("No documents yet.")
