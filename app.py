import streamlit as st

# ================= IMPORT =================
from scripts.phase2_step3_faiss_search import search_icd
from scripts.phase2_step4_explanation_engine import explain_icd

# ================= OCR + NER =================
from app.ingestion.ocr_ingestor import extract_text_from_image
from app.services.medical_ner import build_medical_text

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="ICD-10 Intelligent Search",
    layout="wide"
)

# ================= TITLE =================
st.title("🧠 ICD-10 Intelligent Search & Explanation System")

st.markdown("""
Search clinical text OR upload clinical images to retrieve:

✅ ICD-10 Codes  
✅ Semantic Similarity Search  
✅ ICD Hierarchy  
✅ Clinical Notes  
✅ Top-K Similar ICD Codes  
""")

# =========================================================
# INPUT TYPE
# =========================================================
st.markdown("## 📥 Select Input Type")

input_type = st.radio(
    "Choose Clinical Input Type",
    ["Text Input", "Image Input"],
    horizontal=True
)

query = ""
submitted = False

# =========================================================
# TEXT INPUT
# =========================================================
if input_type == "Text Input":

    with st.form("search_form"):

        query = st.text_input(
            "🔍 Enter clinical text",
            placeholder="e.g. Hypertrophic scar"
        )

        top_k = st.selectbox(
            "Number of similar ICD results (Top-K)",
            [3, 5, 10],
            index=1
        )

        submitted = st.form_submit_button("🔎 Search ICD Codes")

# =========================================================
# IMAGE INPUT
# =========================================================
else:

    with st.form("image_form"):

        uploaded_image = st.file_uploader(
            "📤 Upload Prescription / Clinical Image",
            type=["png", "jpg", "jpeg"]
        )

        top_k = st.selectbox(
            "Number of similar ICD results (Top-K)",
            [3, 5, 10],
            index=1
        )

        submitted = st.form_submit_button("🧠 Extract & Search")

    # ================= OCR PROCESS =================
    if submitted and uploaded_image:

        with st.spinner("🔄 Running Google Vision OCR..."):

            # RAW OCR
            raw_text = extract_text_from_image(
                uploaded_image.read()
            )

            # CLEAN MEDICAL TEXT
            query = build_medical_text(raw_text)

        st.success("✅ Medical text extracted successfully")

        # ================= RAW OCR =================
        st.markdown("### 📝 Raw OCR Text")
        st.text(raw_text)

        # ================= CLEAN TERMS =================
        st.markdown("### 🧠 Extracted Medical Terms")
        st.text(query)

# =========================================================
# RESULTS
# =========================================================
if submitted and query.strip():

    with st.spinner("🔄 Searching ICD-10 codes..."):

        results = search_icd(query, top_k=top_k)

    # ================= NO RESULTS =================
    if not results:

        st.error("❌ No ICD-10 results found.")
        st.stop()

    # =====================================================
    # MAIN RESULT
    # =====================================================
    main = results[0]

    st.success("✅ Best Match Found")

    st.markdown("## 🏷 Main ICD-10 Code")

    similarity_score = main.get(
        "final_score",
        main.get("score", 0)
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        st.markdown(
            f"""
            ### **{main['code']} – {main['name']}**

            **📂 Category:**  
            {main['category']}

            **📘 Chapter:**  
            {main['chapter']}
            """
        )

    with col2:

        st.metric(
            label="Similarity Score",
            value=f"{similarity_score:.4f}"
        )

    # =====================================================
    # MODEL INFO
    # =====================================================
    if "model_used" in main:

        st.info(
            f"🧠 Retrieval Model Used: **{main['model_used']}**"
        )

    # =====================================================
    # EXPLANATION ENGINE
    # =====================================================
    explanation = explain_icd(main["code"])

    st.markdown("---")

    st.markdown("## 🧾 ICD-10 Code Explanation")

    col1, col2 = st.columns(2)

    # ================= LEFT SIDE =================
    with col1:

        st.markdown("### 📕 Code Structure")

        cs = explanation["code_structure"]

        st.markdown(
            f"""
            - **Parent Code:** `{cs['parent_code']}`
            - **Parent Meaning:** {cs['parent_meaning']}

            - **Subcategory Suffix:** `{cs['subcategory_suffix']}`
            - **Subcategory Meaning:** {cs['subcategory_meaning']}
            """
        )

    # ================= RIGHT SIDE =================
    with col2:

        st.markdown("### 📘 Clinical Notes")

        notes = explanation["clinical_notes"]

        if notes["includes"]:
            st.success(f"✅ Includes: {notes['includes']}")

        if notes["excludes1"]:
            st.error(f"⛔ Excludes1: {notes['excludes1']}")

        if notes["excludes2"]:
            st.warning(f"⚠️ Excludes2: {notes['excludes2']}")

        if notes["code_first"]:
            st.info(f"📌 Code First: {notes['code_first']}")

        if notes["use_additional_code"]:
            st.info(f"➕ Use Additional Code: {notes['use_additional_code']}")

    # =====================================================
    # TOP-K RESULTS
    # =====================================================
    if len(results) > 1:

        st.markdown("---")

        st.markdown("## 🔁 Top Similar ICD-10 Codes")

        for idx, r in enumerate(results[1:], start=2):

            score = r.get(
                "final_score",
                r.get("score", 0)
            )

            with st.expander(
                f"{idx}. {r['code']} – {r['name']}"
            ):

                st.markdown(
                    f"""
                    **📂 Category:**  
                    {r['category']}

                    **📘 Chapter:**  
                    {r['chapter']}

                    **📊 Similarity Score:**  
                    `{score:.4f}`

                    **🧠 Model Used:**  
                    {r['model_used']}
                    """
                )

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")

st.caption("""
AI-Based ICD-10 Intelligent Retrieval System  
Powered by PubMedBERT + FAISS + Google Vision OCR + Medical NER
""")